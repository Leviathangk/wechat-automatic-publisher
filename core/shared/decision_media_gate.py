"""Multimodal relevance & watermark gate for candidate article photos via Gemini Decision 2."""
from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from loguru import logger

from core.shared import gemini_decisions
from core.shared.gemini_decisions import DecisionError
from core.shared.runtime import WorkflowCancelled


def call_decision2(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """Delegate dynamically to `gemini_decisions.call_decision2` to avoid stale mock bindings."""
    return gemini_decisions.call_decision2(*args, **kwargs)

_MAX_IMAGES_PER_CALL = 16


def get_media_gate_mode() -> str:
    """Return active media gate mode: 'off' (default), 'shadow', or 'active'."""
    raw = os.getenv("WECHAT_DECISION2_MEDIA_MODE", "off").strip().lower()
    if raw in ("shadow", "active"):
        return raw
    return "off"


def _detect_image_mime(raw: bytes, path_str: str) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    ext = Path(path_str).suffix.lower()
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    return "image/jpeg"


def evaluate_candidate_images(
    images: Dict[int, Tuple[str, Any]],
    *,
    slots: Optional[Dict[int, str]] = None,
    cover_title: str = "",
    section_contexts: Optional[Dict[int, str]] = None,
    mode: Optional[str] = None,
    min_reject_confidence: float = 0.70,
) -> Tuple[set[int], Dict[int, Dict[str, Any]]]:
    """Evaluate all candidate images in one multimodal Decision 2 call.

    Returns (rejected_indices, verdict_by_index). Failing open returns empty rejections.
    """
    eff_mode = (mode or get_media_gate_mode()).strip().lower()
    if eff_mode not in ("shadow", "active") or not images:
        return set(), {}

    slot_map = slots or {}
    ctx_map = section_contexts or {}

    input_blocks: List[Dict[str, Any]] = []
    if cover_title or slot_map:
        header_lines = [f"文章标题：{cover_title}" if cover_title else "文章配图审核任务"]
        input_blocks.append({"type": "text", "text": "\n".join(header_lines)})

    questions: Dict[str, Dict[str, Any]] = {}
    evaluated_indices: List[int] = []

    for index in sorted(images.keys()):
        if len(evaluated_indices) >= _MAX_IMAGES_PER_CALL:
            break
        entry = images[index]
        img_path = entry[0] if isinstance(entry, (tuple, list)) else str(entry)
        if not img_path:
            continue
        p = Path(img_path)
        if not p.is_file():
            continue
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        if not raw:
            continue

        mime_type = _detect_image_mime(raw, img_path)
        b64_data = base64.b64encode(raw).decode("ascii")
        kw = slot_map.get(index, "")
        sec = ctx_map.get(index, "")

        input_blocks.append(
            {
                "type": "text",
                "text": f"[图位 slot_{index}] 检索词：{kw or '未提供'}；段落语境：{sec or '正文配图'}",
            }
        )
        input_blocks.append({"type": "image", "data": b64_data, "mime_type": mime_type})

        questions[f"slot_{index}"] = {
            "type": "choice",
            "instructions": (
                f"审核 [图位 slot_{index}]（关键词「{kw}」，段落「{sec or cover_title}」）："
                "判断该图片是否清晰且贴合文章科技语境（relevant）、严重跑题/无关摆拍（off_topic），"
                "或包含明显商业水印/低质广告横幅/模糊截图（watermarked_or_junk）。"
            ),
            "criteria": {
                "relevant": "清晰、无水印且高度贴合该段落或文章科技主题",
                "off_topic": "主题明显不符、无关人物生活照或误命中多义词",
                "watermarked_or_junk": "包含明显版权水印、二维码引流、广告横幅或严重模糊残缺",
            },
        }
        evaluated_indices.append(index)

    if not questions:
        return set(), {}

    try:
        res = call_decision2(
            input_blocks,
            questions,
            task="media_gate",
            mode=eff_mode,
            case_key=cover_title or f"slots_{len(questions)}",
        )
    except WorkflowCancelled:
        raise
    except (DecisionError, Exception) as exc:
        logger.warning("Decision 2 media gate degraded (keeping candidates): {}", exc)
        return set(), {}

    answers = res.get("answers", {})
    rejected: set[int] = set()
    verdicts: Dict[int, Dict[str, Any]] = {}

    for index in evaluated_indices:
        qkey = f"slot_{index}"
        ans = answers.get(qkey) or {}
        choice = str(ans.get("choice", "relevant"))
        conf = float(ans.get("confidence", 0.0))
        is_rejected = choice in ("off_topic", "watermarked_or_junk") and conf >= min_reject_confidence
        verdicts[index] = {
            "choice": choice,
            "confidence": conf,
            "rejected": is_rejected,
            "mode": eff_mode,
        }
        if is_rejected:
            rejected.add(index)

    if rejected:
        logger.info(
            "  [Decision2 图源门禁 mode={}] 识别低质/跑题候选槽位: {}",
            eff_mode,
            {idx: verdicts[idx] for idx in sorted(rejected)},
        )

    return rejected, verdicts


__all__ = [
    "DecisionError",
    "call_decision2",
    "evaluate_candidate_images",
    "get_media_gate_mode",
]
