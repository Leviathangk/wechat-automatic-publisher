"""Calibrated semantic deduplication for titles and DailyKnowledge concepts via Gemini Decision 2."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from loguru import logger

from core.shared import gemini_decisions
from core.shared.gemini_decisions import DecisionError
from core.shared.runtime import WorkflowCancelled


def call_decision2(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """Delegate dynamically to `gemini_decisions.call_decision2` to avoid stale mock bindings."""
    return gemini_decisions.call_decision2(*args, **kwargs)


def get_dedup_mode() -> str:
    """Return active dedup mode: 'off' (default), 'shadow', or 'active'."""
    raw = os.getenv("WECHAT_DECISION2_DEDUP_MODE", "off").strip().lower()
    if raw in ("shadow", "active"):
        return raw
    return "off"


def _fetch_title_publish_dates(titles: Sequence[str]) -> Dict[str, str]:
    """Best-effort lookup of publish_date values for candidate historical titles."""
    clean_titles = [str(t).strip() for t in titles if str(t).strip()]
    if not clean_titles:
        return {}
    try:
        from core.db.manager import db_manager
        from core.db.models import ArticleHistory
    except Exception:
        return {}

    session = None
    try:
        session = db_manager.get_session()
        rows = (
            session.query(ArticleHistory.title, ArticleHistory.publish_date)
            .filter(ArticleHistory.title.in_(clean_titles))
            .order_by(ArticleHistory.publish_date.desc())
            .all()
        )
        mapping: Dict[str, str] = {}
        for title_val, pub_date in rows:
            if title_val and pub_date and title_val not in mapping:
                mapping[str(title_val)] = str(pub_date)
        return mapping
    except Exception as exc:
        logger.debug("Lookup publish_date skipped: {}", exc)
        return {}
    finally:
        try:
            db_manager.remove_session()
        except Exception:
            pass


def _fetch_concept_domains(concepts: Sequence[str]) -> Dict[str, str]:
    """Best-effort lookup of domain values for candidate DailyConcept records."""
    clean_concepts = [str(c).strip() for c in concepts if str(c).strip()]
    if not clean_concepts:
        return {}
    try:
        from daily_knowledge import database
        from daily_knowledge.models import DailyConcept
    except Exception:
        return {}

    try:
        session = database.db.get_session()
        rows = (
            session.query(DailyConcept.concept_name, DailyConcept.domain)
            .filter(DailyConcept.concept_name.in_(clean_concepts))
            .all()
        )
        mapping: Dict[str, str] = {}
        for cname, domain in rows:
            if cname and domain and cname not in mapping:
                mapping[str(cname)] = str(domain)
        return mapping
    except Exception as exc:
        logger.debug("Lookup concept domain skipped: {}", exc)
        return {}
    finally:
        try:
            database.db.remove_session()
        except Exception:
            pass


def check_title_duplicate_decision2(
    new_title: str,
    candidates: Sequence[str],
    *,
    mode: Optional[str] = None,
    min_confidence: float = 0.70,
    max_candidates: int = 15,
) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """Classify whether `new_title` semantically duplicates any historical candidate."""
    eff_mode = (mode or get_dedup_mode()).strip().lower()
    capped = [str(c).strip() for c in candidates if str(c).strip()][:max_candidates]
    if not capped:
        return False, None, {"mode": eff_mode, "skipped": True}

    pub_dates = _fetch_title_publish_dates(capped)
    lines: List[str] = []
    criteria: Dict[str, str] = {}
    for idx, title in enumerate(capped):
        key = f"cand_{idx}"
        date_tag = f" [发布日期: {pub_dates[title]}]" if pub_dates.get(title) else ""
        lines.append(f"- {key}: {title}{date_tag}")
        criteria[key] = f"与历史标题「{title}」{date_tag} 报道同一核心事件或高度重合议题"
    criteria["none"] = "与以上所有历史标题均不构成同一核心事件/议题的语义重复"

    input_text = (
        f"待发布候选标题：{str(new_title).strip()}\n\n"
        "已发布历史标题候选列表：\n"
        + "\n".join(lines)
    )
    questions = {
        "duplicate_match": {
            "type": "choice",
            "instructions": (
                "判断【待发布候选标题】是否与上述历史标题列表中的某一篇覆盖同一个核心新闻事件、"
                "同一开源项目发布或同一核心技术议题（即使措辞不同也算重复）。若匹配某篇则返回对应 cand_i，否则返回 none。"
            ),
            "criteria": criteria,
        }
    }

    res = call_decision2(
        input_text,
        questions,
        task="title_dedup",
        mode=eff_mode,
        case_key=str(new_title).strip(),
    )
    ans = res["answers"]["duplicate_match"]
    choice = str(ans.get("choice", "none"))
    confidence = float(ans.get("confidence", 0.0))

    if choice.startswith("cand_") and confidence >= min_confidence:
        try:
            idx = int(choice.split("_", 1)[1])
            if 0 <= idx < len(capped):
                return True, capped[idx], {
                    "mode": eff_mode,
                    "choice": choice,
                    "confidence": confidence,
                    "total_input_tokens": res.get("total_input_tokens"),
                }
        except ValueError:
            pass

    return False, None, {
        "mode": eff_mode,
        "choice": choice,
        "confidence": confidence,
        "total_input_tokens": res.get("total_input_tokens"),
    }


def check_concept_duplicate_decision2(
    new_concept: str,
    historical_concepts: Sequence[str],
    *,
    mode: Optional[str] = None,
    min_confidence: float = 0.70,
    max_candidates: int = 50,
) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """Classify whether a DailyKnowledge `new_concept` duplicates any recent concept."""
    eff_mode = (mode or get_dedup_mode()).strip().lower()
    capped = [str(c).strip() for c in historical_concepts if str(c).strip()][:max_candidates]
    if not capped:
        return False, None, {"mode": eff_mode, "skipped": True}

    domains = _fetch_concept_domains(capped)
    lines: List[str] = []
    criteria: Dict[str, str] = {}
    for idx, concept in enumerate(capped):
        key = f"cand_{idx}"
        domain_tag = f" [领域: {domains[concept]}]" if domains.get(concept) else ""
        lines.append(f"- {key}: {concept}{domain_tag}")
        criteria[key] = f"与历史概念「{concept}」{domain_tag} 在技术原理或术语定义上等价或高度重合"
    criteria["none"] = "与以上历史概念均不重复，属于独立的新技术概念"

    input_text = (
        f"新生成科普概念：{str(new_concept).strip()}\n\n"
        f"最近已发布概念列表（共 {len(capped)} 个）：\n"
        + "\n".join(lines)
    )
    questions = {
        "duplicate_match": {
            "type": "choice",
            "instructions": (
                "判断【新生成科普概念】是否与历史概念列表中任一项在技术语义上等价或高度重合"
                "（例如中英文同义、缩写与全称、核心机制相同）。若重复则返回对应 cand_i，否则返回 none。"
            ),
            "criteria": criteria,
        }
    }

    res = call_decision2(
        input_text,
        questions,
        task="concept_dedup",
        mode=eff_mode,
        case_key=str(new_concept).strip(),
    )
    ans = res["answers"]["duplicate_match"]
    choice = str(ans.get("choice", "none"))
    confidence = float(ans.get("confidence", 0.0))

    if choice.startswith("cand_") and confidence >= min_confidence:
        try:
            idx = int(choice.split("_", 1)[1])
            if 0 <= idx < len(capped):
                return True, capped[idx], {
                    "mode": eff_mode,
                    "choice": choice,
                    "confidence": confidence,
                    "total_input_tokens": res.get("total_input_tokens"),
                }
        except ValueError:
            pass

    return False, None, {
        "mode": eff_mode,
        "choice": choice,
        "confidence": confidence,
        "total_input_tokens": res.get("total_input_tokens"),
    }


__all__ = [
    "DecisionError",
    "WorkflowCancelled",
    "call_decision2",
    "check_concept_duplicate_decision2",
    "check_title_duplicate_decision2",
    "get_dedup_mode",
]
