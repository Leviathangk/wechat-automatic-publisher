"""Client, strict validator, and privacy-safe metrics for Gemini Decision 2."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from urllib.parse import urlsplit, urlunsplit

import requests
from loguru import logger

import config  # ensures .env is loaded on import when present
from core.shared.runtime import WorkflowCancelled, check_cancelled

DEFAULT_DECISION_GATEWAY_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
DEFAULT_DECISION_MODEL = "gemini-decision-2"
DEFAULT_METRICS_PATH = Path("data") / "logs" / "decision2_metrics.jsonl"
PROBABILITY_SUM_TOLERANCE = 0.05

_PINNED_EXACT_HOSTS = frozenset({
    "generativelanguage.googleapis.com",
    "draw.239020.xyz",
})
_HOST_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_VALID_QUESTION_TYPES = frozenset({"noul", "choice", "score"})
_METRICS_LOCK = threading.Lock()


class DecisionError(RuntimeError):
    """Base error raised when a Gemini Decision 2 call fails or returns invalid data."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "decision_error",
        status_code: Optional[int] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.details = details or {}


class DecisionConfigError(DecisionError):
    """Raised when gateway URL, allowlist, credentials, or request config is invalid."""


class DecisionTransportError(DecisionError):
    """Raised when HTTP transport fails, redirects, or returns non-200 status."""


class DecisionResponseError(DecisionError):
    """Raised when gateway HTTP body cannot be decoded as JSON."""


class DecisionValidationError(DecisionError):
    """Raised when decision response fails strict schema or probability checks."""


def is_allowed_gateway_host(hostname: str) -> bool:
    """Check whether hostname matches the pinned Decision gateway allowlist."""
    host = (hostname or "").strip().lower().rstrip(".")
    if not host:
        return False
    if host in _PINNED_EXACT_HOSTS:
        return True
    if host.endswith(".run.app"):
        prefix = host[: -len(".run.app")]
        if not prefix:
            return False
        labels = prefix.split(".")
        return all(bool(_HOST_LABEL_RE.fullmatch(label)) for label in labels)
    return False


def validate_gateway_url(url: str) -> str:
    """Validate and normalize Decision gateway URL against scheme and pinned host allowlist."""
    if not isinstance(url, str) or not url.strip():
        raise DecisionConfigError("Decision gateway URL must be a non-empty string", code="empty_url")
    raw = url.strip()
    if any(ch.isspace() or ord(ch) < 32 for ch in raw):
        raise DecisionConfigError("Decision gateway URL contains invalid whitespace or control characters", code="invalid_url")
    try:
        parsed = urlsplit(raw)
    except ValueError as exc:
        raise DecisionConfigError("Invalid Decision gateway URL", code="invalid_url") from exc

    if parsed.scheme.lower() != "https":
        raise DecisionConfigError("Decision gateway URL must use HTTPS", code="invalid_scheme")
    if parsed.username is not None or parsed.password is not None:
        raise DecisionConfigError("Decision gateway URL must not embed credentials", code="invalid_userinfo")
    if parsed.port not in (None, 443):
        raise DecisionConfigError("Decision gateway URL must use default HTTPS port 443", code="invalid_port")

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not is_allowed_gateway_host(hostname):
        raise DecisionConfigError(
            f"Decision gateway host '{hostname}' is not in pinned allowlist",
            code="unpinned_host",
        )

    path = parsed.path or ""
    if path in ("", "/"):
        path = "/v1beta/decisions"
    elif path.rstrip("/") == "/v1beta":
        path = "/v1beta/decisions"

    return urlunsplit(("https", hostname, path, parsed.query, ""))


def resolve_decision_gateway_url(gateway_url: Optional[str] = None) -> str:
    """Resolve and validate the Decision 2 endpoint URL."""
    raw = (
        (gateway_url or "").strip()
        or os.getenv("WECHAT_DECISION_GATEWAY_URL", "").strip()
        or os.getenv("DECISION_GATEWAY_URL", "").strip()
        or DEFAULT_DECISION_GATEWAY_URL
    )
    return validate_gateway_url(raw)


def resolve_decision_credentials(
    gateway_url: str,
    *,
    api_key: Optional[str] = None,
    proxy_secret: Optional[str] = None,
) -> tuple[str, str]:
    """Resolve API key and optional relay secret from environment variables."""
    resolved_key = (api_key or "").strip()
    if not resolved_key:
        resolved_key = os.getenv("WECHAT_DECISION_API_KEY", "").strip()
    if not resolved_key:
        resolved_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not resolved_key:
        raw_keys = os.getenv("GEMINI_API_KEYS", "")
        for part in raw_keys.split(","):
            candidate = part.strip()
            if candidate:
                resolved_key = candidate
                break

    resolved_secret = (proxy_secret or "").strip()
    if not resolved_secret:
        resolved_secret = (
            os.getenv("WECHAT_DECISION_PROXY_SECRET", "").strip()
            or os.getenv("DECISION_PROXY_SECRET", "").strip()
            or os.getenv("GEMINI_PROXY_TOKEN", "").strip()
        )

    host = (urlsplit(gateway_url).hostname or "").strip().lower()
    if host == "generativelanguage.googleapis.com" and not resolved_key:
        raise DecisionConfigError(
            "Missing Gemini Decision API key (WECHAT_DECISION_API_KEY / GEMINI_API_KEY / GEMINI_API_KEYS)",
            code="missing_api_key",
        )
    if not resolved_key and not resolved_secret:
        raise DecisionConfigError(
            "Missing Gemini Decision credentials (API key or relay secret)",
            code="missing_credentials",
        )
    return resolved_key, resolved_secret


def validate_decision_questions(questions: Dict[str, Dict[str, Any]]) -> None:
    """Validate Decision 2 question definitions before dispatch."""
    if not isinstance(questions, dict) or not (1 <= len(questions) <= 1000):
        raise DecisionConfigError("questions must be a dict with 1 to 1000 entries", code="invalid_questions")
    for qid, spec in questions.items():
        if not isinstance(qid, str) or not qid.strip():
            raise DecisionConfigError("Question ID must be a non-empty string", code="invalid_question_id")
        if not isinstance(spec, dict):
            raise DecisionConfigError(f"Question '{qid}' spec must be a dict", code="invalid_question_spec")
        qtype = spec.get("type")
        if qtype not in _VALID_QUESTION_TYPES:
            raise DecisionConfigError(f"Question '{qid}' has unsupported type '{qtype}'", code="invalid_question_type")
        instructions = spec.get("instructions")
        if not isinstance(instructions, str) or not instructions.strip():
            raise DecisionConfigError(f"Question '{qid}' requires non-empty instructions", code="missing_instructions")
        if qtype == "choice":
            criteria = spec.get("criteria")
            if not isinstance(criteria, dict) or not (2 <= len(criteria) <= 255):
                raise DecisionConfigError(
                    f"Choice question '{qid}' criteria must map 2 to 255 option IDs",
                    code="invalid_choice_criteria",
                )
            for opt_id in criteria:
                if not isinstance(opt_id, str) or not opt_id.strip():
                    raise DecisionConfigError(
                        f"Choice question '{qid}' option ID must be a non-empty string",
                        code="invalid_choice_option",
                    )
        elif qtype == "score":
            criteria = spec.get("criteria")
            if not isinstance(criteria, (list, tuple)) or not (2 <= len(criteria) <= 255):
                raise DecisionConfigError(
                    f"Score question '{qid}' criteria must list 2 to 255 rubric levels",
                    code="invalid_score_criteria",
                )


def _is_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _is_finite_unit_float(val: Any) -> bool:
    return _is_finite_number(val) and 0.0 <= float(val) <= 1.0


def _validate_probability_map(
    probs: Any,
    expected_keys: set[str],
    qid: str,
) -> Dict[str, float]:
    if not isinstance(probs, dict):
        raise DecisionValidationError(f"Answer '{qid}' probabilities must be a dict", code="invalid_probabilities")
    if set(probs.keys()) != expected_keys:
        raise DecisionValidationError(
            f"Answer '{qid}' probability keys mismatch expected options",
            code="invalid_probability_keys",
        )
    normalized: Dict[str, float] = {}
    total = 0.0
    for key, raw_prob in probs.items():
        if not _is_finite_unit_float(raw_prob):
            raise DecisionValidationError(
                f"Answer '{qid}' probability for '{key}' must be finite in [0, 1]",
                code="invalid_probability_value",
            )
        p = float(raw_prob)
        normalized[key] = p
        total += p
    if abs(total - 1.0) > PROBABILITY_SUM_TOLERANCE:
        raise DecisionValidationError(
            f"Answer '{qid}' probabilities sum to {total:.4f}, outside tolerance of 1.0",
            code="probability_sum_out_of_range",
        )
    return normalized


def validate_decision_response(
    raw_response: Any,
    expected_questions: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Strictly validate a Gemini Decision 2 response against expected question schemas."""
    if not isinstance(raw_response, dict):
        raise DecisionValidationError("Decision response must be a JSON object", code="invalid_response_type")
    answers = raw_response.get("answers")
    if not isinstance(answers, dict):
        raise DecisionValidationError("Decision response missing 'answers' object", code="missing_answers")

    expected_ids = set(expected_questions.keys())
    actual_ids = set(answers.keys())
    if expected_ids != actual_ids:
        raise DecisionValidationError(
            "Decision response question IDs do not match requested questions",
            code="question_id_mismatch",
            details={"missing": sorted(expected_ids - actual_ids), "unexpected": sorted(actual_ids - expected_ids)},
        )

    validated_answers: Dict[str, Dict[str, Any]] = {}
    for qid, qspec in expected_questions.items():
        ans = answers[qid]
        if not isinstance(ans, dict):
            raise DecisionValidationError(f"Answer '{qid}' must be an object", code="invalid_answer_type")
        expected_type = qspec["type"]
        if ans.get("type") != expected_type:
            raise DecisionValidationError(
                f"Answer '{qid}' type '{ans.get('type')}' != expected '{expected_type}'",
                code="answer_type_mismatch",
            )
        conf = ans.get("confidence")
        if not _is_finite_unit_float(conf):
            raise DecisionValidationError(
                f"Answer '{qid}' confidence must be finite in [0, 1]",
                code="invalid_confidence",
            )
        conf_val = float(conf)

        if expected_type == "noul":
            noul_prob = ans.get("noul")
            if not _is_finite_unit_float(noul_prob):
                raise DecisionValidationError(
                    f"Answer '{qid}' noul probability must be finite in [0, 1]",
                    code="invalid_noul_value",
                )
            entry: Dict[str, Any] = {
                "type": "noul",
                "noul": float(noul_prob),
                "confidence": conf_val,
            }
            if "probabilities" in ans and ans["probabilities"] is not None:
                raw_probs = ans["probabilities"]
                if not isinstance(raw_probs, dict) or not raw_probs:
                    raise DecisionValidationError(f"Answer '{qid}' probabilities invalid", code="invalid_probabilities")
                entry["probabilities"] = _validate_probability_map(raw_probs, set(raw_probs.keys()), qid)
            validated_answers[qid] = entry

        elif expected_type == "choice":
            allowed_keys = set(qspec["criteria"].keys())
            chosen = ans.get("choice")
            if not isinstance(chosen, str) or chosen not in allowed_keys:
                raise DecisionValidationError(
                    f"Answer '{qid}' choice '{chosen}' is not in allowed criteria",
                    code="invalid_choice_key",
                )
            norm_probs = _validate_probability_map(ans.get("probabilities"), allowed_keys, qid)
            max_prob = max(norm_probs.values())
            if norm_probs[chosen] + 1e-9 < max_prob:
                raise DecisionValidationError(
                    f"Answer '{qid}' selected choice '{chosen}' does not match max probability",
                    code="choice_not_argmax",
                )
            validated_answers[qid] = {
                "type": "choice",
                "choice": chosen,
                "probabilities": norm_probs,
                "confidence": conf_val,
            }

        elif expected_type == "score":
            num_levels = len(qspec["criteria"])
            allowed_keys = {str(idx) for idx in range(num_levels)}
            score_raw = ans.get("score")
            if not _is_finite_number(score_raw):
                raise DecisionValidationError(
                    f"Answer '{qid}' score must be a finite number",
                    code="invalid_score_value",
                )
            score_val = float(score_raw)
            if score_val < 0.0 or score_val > float(num_levels - 1):
                raise DecisionValidationError(
                    f"Answer '{qid}' score {score_val} outside [0, {num_levels - 1}]",
                    code="score_out_of_range",
                )
            norm_probs = _validate_probability_map(ans.get("probabilities"), allowed_keys, qid)
            entry = {
                "type": "score",
                "score": score_val,
                "probabilities": norm_probs,
                "confidence": conf_val,
            }
            legend = ans.get("legend")
            if legend is not None:
                if not isinstance(legend, dict) or not set(legend.keys()).issubset(allowed_keys):
                    raise DecisionValidationError(
                        f"Answer '{qid}' legend keys invalid",
                        code="invalid_legend",
                    )
                entry["legend"] = dict(legend)
            validated_answers[qid] = entry

    raw_usage = raw_response.get("usage")
    raw_tokens = raw_usage.get("total_input_tokens") if isinstance(raw_usage, dict) else None
    if isinstance(raw_tokens, int) and not isinstance(raw_tokens, bool) and raw_tokens >= 0:
        total_input_tokens: Optional[int] = raw_tokens
        usage_status = "recorded"
        usage_pending = False
    else:
        total_input_tokens = None
        usage_status = "usage_pending_reconciliation"
        usage_pending = True

    return {
        "answers": validated_answers,
        "usage": {
            "total_input_tokens": total_input_tokens,
            "usage_status": usage_status,
            "usage_pending_reconciliation": usage_pending,
            "raw": dict(raw_usage) if isinstance(raw_usage, dict) else None,
        },
        "total_input_tokens": total_input_tokens,
        "usage_status": usage_status,
        "usage_pending_reconciliation": usage_pending,
    }


def compute_case_hash(*parts: Any) -> str:
    """Compute an anonymous SHA-256 hash identifying a decision case without storing raw text."""
    serialized = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _summarize_enum_answers(answers: Optional[Dict[str, Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    if not answers:
        return None
    summary: Dict[str, Any] = {}
    for qid, ans in answers.items():
        qtype = ans.get("type")
        if qtype == "choice":
            summary[qid] = ans.get("choice")
        elif qtype == "noul":
            summary[qid] = round(float(ans["noul"]), 4)
        elif qtype == "score":
            summary[qid] = round(float(ans["score"]), 4)
    return summary


def record_decision_metric(
    *,
    case_hash: str,
    mode: str,
    enum_value: Any,
    latency_ms: float,
    input_tokens: Optional[int],
    status: str,
    task: str = "",
    usage_status: Optional[str] = None,
    error_type: str = "",
    metrics_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Append an anonymous Decision 2 metric line to a local JSONL file."""
    target = Path(
        metrics_path
        or os.getenv("WECHAT_DECISION_METRICS_PATH", "").strip()
        or DEFAULT_METRICS_PATH
    )
    resolved_usage_status = usage_status or (
        "recorded" if isinstance(input_tokens, int) and not isinstance(input_tokens, bool) else "usage_pending_reconciliation"
    )
    record: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "case_hash": str(case_hash),
        "task": str(task or ""),
        "mode": str(mode),
        "enum": enum_value,
        "latency_ms": round(float(latency_ms), 2),
        "input_tokens": input_tokens if isinstance(input_tokens, int) and not isinstance(input_tokens, bool) else None,
        "usage_status": resolved_usage_status,
        "status": str(status),
    }
    if error_type:
        record["error_type"] = str(error_type)

    try:
        with _METRICS_LOCK:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.debug("Decision 2 metrics write skipped ({}): {}", target, exc)
    return record


def _default_requests_transport(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: float):
    return requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=timeout,
        allow_redirects=False,
    )


def _decode_transport_result(result: Any) -> Dict[str, Any]:
    if isinstance(result, dict):
        return result
    if isinstance(result, tuple) and len(result) == 2:
        status_code, body = result
        if status_code in (301, 302, 303, 307, 308):
            raise DecisionTransportError(f"Gateway redirect refused (HTTP {status_code})", code="redirect_blocked", status_code=status_code)
        if status_code != 200:
            raise DecisionTransportError(f"Decision gateway returned HTTP {status_code}", code="http_error", status_code=status_code)
        if isinstance(body, dict):
            return body
        if isinstance(body, (str, bytes)):
            try:
                return json.loads(body)
            except ValueError as exc:
                raise DecisionResponseError("Invalid JSON response from decision gateway", code="invalid_json") from exc
        raise DecisionResponseError("Unsupported body returned by decision transport", code="invalid_body")

    status_code = getattr(result, "status_code", None)
    if status_code is not None:
        if status_code in (301, 302, 303, 307, 308) or getattr(result, "is_redirect", False):
            raise DecisionTransportError(
                f"Gateway redirect refused (HTTP {status_code})",
                code="redirect_blocked",
                status_code=status_code,
            )
        if status_code != 200:
            raise DecisionTransportError(
                f"Decision gateway returned HTTP {status_code}",
                code="http_error",
                status_code=status_code,
            )
        try:
            return result.json()
        except ValueError as exc:
            raise DecisionResponseError("Invalid JSON response from decision gateway", code="invalid_json") from exc

    raise DecisionResponseError("Unsupported response returned by decision transport", code="invalid_response")


def call_decision2(
    input_data: Any,
    questions: Dict[str, Dict[str, Any]],
    *,
    model: Optional[str] = None,
    gateway_url: Optional[str] = None,
    api_key: Optional[str] = None,
    proxy_secret: Optional[str] = None,
    timeout: float = 15.0,
    transport: Optional[Callable[[str, Dict[str, str], Dict[str, Any], float], Any]] = None,
    task: str = "",
    mode: str = "active",
    case_key: Optional[str] = None,
    metrics_path: Optional[str | Path] = None,
    record_metrics: bool = True,
) -> Dict[str, Any]:
    """Call Gemini Decision 2 (`gemini-decision-2`), strictly validate response, and record safe metrics."""
    check_cancelled()
    validate_decision_questions(questions)
    resolved_url = resolve_decision_gateway_url(gateway_url)
    resolved_key, resolved_secret = resolve_decision_credentials(
        resolved_url, api_key=api_key, proxy_secret=proxy_secret
    )
    resolved_model = (
        (model or "").strip()
        or os.getenv("WECHAT_DECISION_MODEL", "").strip()
        or DEFAULT_DECISION_MODEL
    )

    headers: Dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "AutoWeChat-Decisions/1.0",
    }
    if resolved_key:
        headers["x-goog-api-key"] = resolved_key
    if resolved_secret:
        headers["X-Relay-Secret"] = resolved_secret

    payload: Dict[str, Any] = {
        "model": resolved_model,
        "input": input_data,
        "questions": questions,
    }

    case_hash = compute_case_hash(task, case_key or "", sorted(questions.keys()))
    start = time.monotonic()
    sender = transport or _default_requests_transport
    try:
        raw_resp = sender(resolved_url, headers, payload, timeout)
        parsed = _decode_transport_result(raw_resp)
        validated = validate_decision_response(parsed, questions)
    except WorkflowCancelled:
        raise
    except DecisionError as exc:
        latency_ms = (time.monotonic() - start) * 1000.0
        if record_metrics:
            record_decision_metric(
                case_hash=case_hash,
                mode=mode,
                enum_value=None,
                latency_ms=latency_ms,
                input_tokens=None,
                status="error",
                task=task,
                usage_status="usage_pending_reconciliation",
                error_type=exc.code or type(exc).__name__,
                metrics_path=metrics_path,
            )
        raise
    except requests.RequestException as exc:
        latency_ms = (time.monotonic() - start) * 1000.0
        if record_metrics:
            record_decision_metric(
                case_hash=case_hash,
                mode=mode,
                enum_value=None,
                latency_ms=latency_ms,
                input_tokens=None,
                status="error",
                task=task,
                usage_status="usage_pending_reconciliation",
                error_type=type(exc).__name__,
                metrics_path=metrics_path,
            )
        raise DecisionTransportError(
            f"Decision transport failed ({type(exc).__name__})",
            code="transport_error",
        ) from exc

    latency_ms = (time.monotonic() - start) * 1000.0
    if record_metrics:
        record_decision_metric(
            case_hash=case_hash,
            mode=mode,
            enum_value=_summarize_enum_answers(validated["answers"]),
            latency_ms=latency_ms,
            input_tokens=validated["total_input_tokens"],
            status="ok",
            task=task,
            usage_status=validated["usage_status"],
            metrics_path=metrics_path,
        )
    validated["latency_ms"] = round(latency_ms, 2)
    validated["model"] = resolved_model
    validated["case_hash"] = case_hash
    return validated


def safe_call_decision2(
    input_data: Any,
    questions: Dict[str, Dict[str, Any]],
    **kwargs: Any,
) -> Dict[str, Any]:
    """Non-raising Decision 2 wrapper returning {'ok': True, ...} or {'ok': False, 'error': ...}."""
    try:
        res = call_decision2(input_data, questions, **kwargs)
        return {"ok": True, **res}
    except WorkflowCancelled:
        raise
    except DecisionError as exc:
        return {
            "ok": False,
            "error": str(exc),
            "error_code": exc.code,
            "error_type": type(exc).__name__,
            "status_code": exc.status_code,
        }
