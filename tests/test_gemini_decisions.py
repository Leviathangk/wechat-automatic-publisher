import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import requests
from PIL import Image


def _make_jpeg_bytes(color="steelblue", size=(640, 420)):
    import io

    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


class TestGeminiDecisionClient:
    def test_default_gateway_and_pinned_allowlist(self, monkeypatch):
        from core.shared.gemini_decisions import (
            DEFAULT_DECISION_GATEWAY_URL,
            DecisionConfigError,
            resolve_decision_gateway_url,
            validate_gateway_url,
        )

        monkeypatch.delenv("WECHAT_DECISION_GATEWAY_URL", raising=False)
        monkeypatch.delenv("DECISION_GATEWAY_URL", raising=False)
        assert resolve_decision_gateway_url() == DEFAULT_DECISION_GATEWAY_URL

        monkeypatch.setenv("DECISION_GATEWAY_URL", "https://my-proxy.a.run.app")
        assert resolve_decision_gateway_url() == "https://my-proxy.a.run.app/v1beta/decisions"

        monkeypatch.setenv("WECHAT_DECISION_GATEWAY_URL", "https://draw.239020.xyz/v1beta/decisions")
        assert resolve_decision_gateway_url() == "https://draw.239020.xyz/v1beta/decisions"

        for bad_url in (
            "https://evil.example.com/v1beta/decisions",
            "https://draw.239020.xyz.evil.com/v1beta/decisions",
            "https://notrun.app/v1beta/decisions",
            "https://127.0.0.1/v1beta/decisions",
            "http://generativelanguage.googleapis.com/v1beta/decisions",
            "https://user:pass@generativelanguage.googleapis.com/v1beta/decisions",
        ):
            with pytest.raises(DecisionConfigError):
                validate_gateway_url(bad_url)

    def test_headers_key_precedence_and_optional_relay_secret(self, monkeypatch):
        from core.shared.gemini_decisions import DecisionConfigError, call_decision2

        monkeypatch.delenv("WECHAT_DECISION_GATEWAY_URL", raising=False)
        monkeypatch.delenv("DECISION_GATEWAY_URL", raising=False)
        monkeypatch.delenv("WECHAT_DECISION_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEYS", raising=False)
        monkeypatch.delenv("WECHAT_DECISION_PROXY_SECRET", raising=False)
        monkeypatch.delenv("DECISION_PROXY_SECRET", raising=False)
        monkeypatch.delenv("GEMINI_PROXY_TOKEN", raising=False)

        called = []

        def transport(url, headers, payload, timeout):
            called.append((url, dict(headers), dict(payload), timeout))
            return {
                "answers": {"q1": {"type": "noul", "noul": 0.91, "confidence": 0.88}},
                "usage": {"total_input_tokens": 42},
            }

        with pytest.raises(DecisionConfigError):
            call_decision2(
                "sample text",
                {"q1": {"type": "noul", "instructions": "Is ok?"}},
                transport=transport,
                record_metrics=False,
            )
        assert called == []

        monkeypatch.setenv("GEMINI_API_KEYS", "pool-key-1,pool-key-2")
        monkeypatch.setenv("GEMINI_API_KEY", "main-gemini-key")
        monkeypatch.setenv("WECHAT_DECISION_API_KEY", "decision-specific-key")
        monkeypatch.setenv("GEMINI_PROXY_TOKEN", "legacy-proxy-token")
        monkeypatch.setenv("WECHAT_DECISION_PROXY_SECRET", "relay-secret-value")

        res = call_decision2(
            "sample text",
            {"q1": {"type": "noul", "instructions": "Is ok?"}},
            transport=transport,
            record_metrics=False,
        )
        assert len(called) == 1
        url, headers, payload, _ = called[0]
        assert url == "https://generativelanguage.googleapis.com/v1beta/decisions"
        assert headers["x-goog-api-key"] == "decision-specific-key"
        assert headers["X-Relay-Secret"] == "relay-secret-value"
        assert payload["model"] == "gemini-decision-2"
        assert res["answers"]["q1"]["noul"] == pytest.approx(0.91)

        # Fallback precedence when WECHAT_DECISION_* omitted
        called.clear()
        monkeypatch.delenv("WECHAT_DECISION_API_KEY")
        monkeypatch.delenv("WECHAT_DECISION_PROXY_SECRET")
        monkeypatch.delenv("GEMINI_PROXY_TOKEN")
        call_decision2(
            "sample text",
            {"q1": {"type": "noul", "instructions": "Is ok?"}},
            transport=transport,
            record_metrics=False,
        )
        assert called[0][1]["x-goog-api-key"] == "main-gemini-key"
        assert "X-Relay-Secret" not in called[0][1]

    def test_requests_disables_redirects_and_no_auto_retry(self, monkeypatch):
        from core.shared.gemini_decisions import DecisionTransportError, call_decision2

        monkeypatch.setenv("WECHAT_DECISION_API_KEY", "fake-key-for-test")
        monkeypatch.delenv("WECHAT_DECISION_GATEWAY_URL", raising=False)
        monkeypatch.delenv("DECISION_GATEWAY_URL", raising=False)

        redirect_resp = Mock(status_code=302, is_redirect=True, headers={"Location": "https://evil.example.com"})
        with patch("core.shared.gemini_decisions.requests.post", return_value=redirect_resp) as mock_post:
            with pytest.raises(DecisionTransportError):
                call_decision2(
                    "input",
                    {"q1": {"type": "noul", "instructions": "check"}},
                    record_metrics=False,
                )
        mock_post.assert_called_once()
        assert mock_post.call_args.kwargs.get("allow_redirects") is False

        server_err = Mock(status_code=503, is_redirect=False, text="unavailable")
        with patch("core.shared.gemini_decisions.requests.post", return_value=server_err) as mock_post2:
            with pytest.raises(DecisionTransportError):
                call_decision2(
                    "input",
                    {"q1": {"type": "noul", "instructions": "check"}},
                    record_metrics=False,
                )
        assert mock_post2.call_count == 1

    def test_validates_choice_noul_score_and_usage_reconciliation(self, monkeypatch):
        from core.shared.gemini_decisions import DecisionValidationError, call_decision2

        monkeypatch.setenv("WECHAT_DECISION_API_KEY", "fake-key-for-test")
        questions = {
            "q_choice": {
                "type": "choice",
                "instructions": "Pick one",
                "criteria": {"a": "opt A", "b": "opt B"},
            },
            "q_noul": {"type": "noul", "instructions": "Yes or no"},
            "q_score": {
                "type": "score",
                "instructions": "Rate 0..2",
                "criteria": ["low", "mid", "high"],
            },
        }

        # Valid including tie in choice and rounded probabilities summing within 0.05; missing usage
        def valid_transport(url, headers, payload, timeout):
            return {
                "answers": {
                    "q_choice": {
                        "type": "choice",
                        "choice": "b",
                        "probabilities": {"a": 0.5, "b": 0.5},
                        "confidence": 0.5,
                    },
                    "q_noul": {"type": "noul", "noul": 0.0, "confidence": 1.0},
                    "q_score": {
                        "type": "score",
                        "score": 1.12,
                        "probabilities": {"0": 0.03, "1": 0.83, "2": 0.15},
                        "legend": {"0": "low", "1": "mid", "2": "high"},
                        "confidence": 0.83,
                    },
                }
            }

        res = call_decision2("text", questions, transport=valid_transport, record_metrics=False)
        assert res["answers"]["q_choice"]["choice"] == "b"
        assert res["usage_status"] == "usage_pending_reconciliation"
        assert res["usage_pending_reconciliation"] is True
        assert res["total_input_tokens"] is None

        # Invalid cases must raise DecisionValidationError
        bad_responses = [
            # missing question id
            {"answers": {"q_choice": {"type": "choice", "choice": "a", "probabilities": {"a": 1.0, "b": 0.0}, "confidence": 1.0}}},
            # mismatched type
            {
                "answers": {
                    "q_choice": {"type": "noul", "noul": 0.5, "confidence": 0.5},
                    "q_noul": {"type": "noul", "noul": 0.5, "confidence": 0.5},
                    "q_score": {"type": "score", "score": 1.0, "probabilities": {"0": 0.0, "1": 1.0, "2": 0.0}, "confidence": 1.0},
                }
            },
            # choice not in criteria
            {
                "answers": {
                    "q_choice": {"type": "choice", "choice": "z", "probabilities": {"a": 0.0, "b": 1.0}, "confidence": 1.0},
                    "q_noul": {"type": "noul", "noul": 0.5, "confidence": 0.5},
                    "q_score": {"type": "score", "score": 1.0, "probabilities": {"0": 0.0, "1": 1.0, "2": 0.0}, "confidence": 1.0},
                }
            },
            # choice does not match max probability
            {
                "answers": {
                    "q_choice": {"type": "choice", "choice": "a", "probabilities": {"a": 0.2, "b": 0.8}, "confidence": 0.8},
                    "q_noul": {"type": "noul", "noul": 0.5, "confidence": 0.5},
                    "q_score": {"type": "score", "score": 1.0, "probabilities": {"0": 0.0, "1": 1.0, "2": 0.0}, "confidence": 1.0},
                }
            },
            # probability sum outside tolerance
            {
                "answers": {
                    "q_choice": {"type": "choice", "choice": "a", "probabilities": {"a": 0.4, "b": 0.4}, "confidence": 0.4},
                    "q_noul": {"type": "noul", "noul": 0.5, "confidence": 0.5},
                    "q_score": {"type": "score", "score": 1.0, "probabilities": {"0": 0.0, "1": 1.0, "2": 0.0}, "confidence": 1.0},
                }
            },
            # non-finite NaN confidence
            {
                "answers": {
                    "q_choice": {"type": "choice", "choice": "a", "probabilities": {"a": 1.0, "b": 0.0}, "confidence": float("nan")},
                    "q_noul": {"type": "noul", "noul": 0.5, "confidence": 0.5},
                    "q_score": {"type": "score", "score": 1.0, "probabilities": {"0": 0.0, "1": 1.0, "2": 0.0}, "confidence": 1.0},
                }
            },
            # score out of range
            {
                "answers": {
                    "q_choice": {"type": "choice", "choice": "a", "probabilities": {"a": 1.0, "b": 0.0}, "confidence": 1.0},
                    "q_noul": {"type": "noul", "noul": 0.5, "confidence": 0.5},
                    "q_score": {"type": "score", "score": 3.5, "probabilities": {"0": 0.0, "1": 0.0, "2": 1.0}, "confidence": 1.0},
                }
            },
        ]
        for bad in bad_responses:
            with pytest.raises(DecisionValidationError):
                call_decision2("text", questions, transport=lambda *_: bad, record_metrics=False)

    def test_metrics_jsonl_omits_raw_text_and_secrets(self, tmp_path, monkeypatch):
        from core.shared.gemini_decisions import call_decision2

        metrics_file = tmp_path / "metrics.jsonl"
        secret_val = "secret-proxy-xyz-999"
        api_key_val = "fake-api-key-abc-777"
        raw_article = "机密测试文章全文内容_SHOULD_NOT_APPEAR"

        monkeypatch.setenv("WECHAT_DECISION_API_KEY", api_key_val)
        monkeypatch.setenv("WECHAT_DECISION_PROXY_SECRET", secret_val)
        monkeypatch.setenv("WECHAT_DECISION_METRICS_PATH", str(metrics_file))

        def transport(url, headers, payload, timeout):
            return {
                "answers": {"q1": {"type": "choice", "choice": "yes", "probabilities": {"yes": 0.9, "no": 0.1}, "confidence": 0.9}},
                "usage": {"total_input_tokens": 123},
            }

        call_decision2(
            raw_article,
            {"q1": {"type": "choice", "instructions": "dup?", "criteria": {"yes": "y", "no": "n"}}},
            transport=transport,
            task="unit_test",
            mode="active",
            case_key="case-1",
        )
        content = metrics_file.read_text(encoding="utf-8")
        assert secret_val not in content
        assert api_key_val not in content
        assert raw_article not in content
        row = json.loads(content.strip())
        assert row["mode"] == "active"
        assert row["input_tokens"] == 123
        assert row["status"] == "ok"
        assert row["enum"]["q1"] == "yes"
        assert row["case_hash"]


class TestDecisionDedup:
    def test_off_mode_makes_zero_decision_calls(self, monkeypatch):
        from core.shared.publisher import _ai_semantic_check
        from daily_knowledge import deduplicator

        monkeypatch.setenv("WECHAT_DECISION2_DEDUP_MODE", "off")
        with (
            patch("core.shared.gemini_decisions.call_decision2") as d2,
            patch("core.shared.llm.call_deepseek_with_retry", return_value="不重复"),
            patch.object(deduplicator.LLMClient, "generate", return_value='{"is_duplicate": false}'),
        ):
            assert _ai_semantic_check("全新AI芯片突破", ["旧AI芯片进展"]) == (False, None)
            assert deduplicator.check_duplicate_with_llm("注意力机制", ["卷积神经网络"]) is False
        d2.assert_not_called()

    def test_title_dedup_shadow_vs_active_and_publish_date_enrichment(self, tmp_path, monkeypatch):
        from core.db.manager import db_manager
        from core.db.models import ArticleHistory
        from core.shared import decision_dedup, publisher

        monkeypatch.setenv("WECHAT_DECISION_API_KEY", "fake-key")
        monkeypatch.setenv("WECHAT_DECISION_METRICS_PATH", str(tmp_path / "m.jsonl"))

        # Insert a matching ArticleHistory record with publish_date
        session = db_manager.get_session()
        try:
            row = ArticleHistory(
                title="英伟达发布下一代推理芯片00",
                source_type="hotspots",
                publish_date="2026-12-10",
                success_status=True,
            )
            session.add(row)
            session.commit()
        finally:
            db_manager.remove_session()

        candidates = [f"英伟达发布下一代推理芯片{i:02d}" for i in range(20)]
        captured_payloads = []

        def fake_transport(url, headers, payload, timeout):
            captured_payloads.append(payload)
            criteria = payload["questions"]["duplicate_match"]["criteria"]
            probs = {k: 0.0 for k in criteria}
            probs["cand_0"] = 0.92
            probs["none"] = 0.08
            return {
                "answers": {
                    "duplicate_match": {
                        "type": "choice",
                        "choice": "cand_0",
                        "probabilities": probs,
                        "confidence": 0.92,
                    }
                },
                "usage": {"total_input_tokens": 200},
            }

        # Shadow mode: keeps legacy return value (False, None) despite Decision 2 saying duplicate
        monkeypatch.setenv("WECHAT_DECISION2_DEDUP_MODE", "shadow")
        with (
            patch.object(decision_dedup, "_DEFAULT_TRANSPORT", fake_transport, create=True),
            patch("core.shared.llm.call_deepseek_with_retry", return_value="不重复"),
        ):
            # Test via decision_dedup.set or monkeypatched call_decision2 transport
            orig_call = decision_dedup.call_decision2

            def wrapped_call(*args, **kwargs):
                kwargs.setdefault("transport", fake_transport)
                return orig_call(*args, **kwargs)

            with patch.object(decision_dedup, "call_decision2", side_effect=wrapped_call):
                is_dup, matched = publisher._ai_semantic_check("英伟达新一代推理芯片细节", candidates)
                assert is_dup is False
                assert matched is None

        # Verify cap <= 15 candidates and publish_date enrichment
        assert len(captured_payloads) == 1
        sent_criteria = captured_payloads[0]["questions"]["duplicate_match"]["criteria"]
        cand_keys = [k for k in sent_criteria if k != "none"]
        assert len(cand_keys) <= 15
        assert "2026-12-10" in str(captured_payloads[0]["input"]) or "2026-12-10" in str(sent_criteria)

        # Active mode: uses Decision 2 verdict without calling DeepSeek
        monkeypatch.setenv("WECHAT_DECISION2_DEDUP_MODE", "active")
        orig_call = decision_dedup.call_decision2

        def wrapped_active(*args, **kwargs):
            kwargs.setdefault("transport", fake_transport)
            return orig_call(*args, **kwargs)

        with (
            patch.object(decision_dedup, "call_decision2", side_effect=wrapped_active),
            patch("core.shared.llm.call_deepseek_with_retry") as legacy_llm,
        ):
            is_dup, matched = publisher._ai_semantic_check("英伟达新一代推理芯片细节", candidates)
        assert is_dup is True
        assert matched is not None
        legacy_llm.assert_not_called()

        # Active mode fallback on DecisionError
        with (
            patch.object(decision_dedup, "call_decision2", side_effect=RuntimeError("boom")),
            patch("core.shared.llm.call_deepseek_with_retry", return_value="不重复") as legacy_fallback,
        ):
            is_dup, matched = publisher._ai_semantic_check("英伟达新一代推理芯片细节", candidates)
        assert is_dup is False
        legacy_fallback.assert_called_once()

    def test_concept_dedup_enriches_domain_caps_at_50_and_falls_back(self, tmp_path, monkeypatch):
        from daily_knowledge import database, deduplicator
        from daily_knowledge.models import DailyConcept
        from core.shared import decision_dedup

        monkeypatch.setenv("WECHAT_DECISION_API_KEY", "fake-key")
        monkeypatch.setenv("WECHAT_DECISION_METRICS_PATH", str(tmp_path / "m.jsonl"))
        monkeypatch.setenv("WECHAT_DECISION2_DEDUP_MODE", "active")

        session = database.db.get_session()
        try:
            existing = session.query(DailyConcept).filter_by(concept_name="KV Cache 显存优化").first()
            if not existing:
                session.add(DailyConcept(concept_name="KV Cache 显存优化", domain="大模型推理底层"))
                session.commit()
        finally:
            database.db.remove_session()

        concepts = ["KV Cache 显存优化"] + [f"Concept_{i}" for i in range(70)]
        captured = []

        def fake_transport(url, headers, payload, timeout):
            captured.append(payload)
            criteria = payload["questions"]["duplicate_match"]["criteria"]
            probs = {k: 0.0 for k in criteria}
            probs["cand_0"] = 0.95
            probs["none"] = 0.05
            return {
                "answers": {
                    "duplicate_match": {
                        "type": "choice",
                        "choice": "cand_0",
                        "probabilities": probs,
                        "confidence": 0.95,
                    }
                },
                "usage": {"total_input_tokens": 150},
            }

        orig_call = decision_dedup.call_decision2

        def wrapped(*args, **kwargs):
            kwargs.setdefault("transport", fake_transport)
            return orig_call(*args, **kwargs)

        with (
            patch.object(decision_dedup, "call_decision2", side_effect=wrapped),
            patch.object(deduplicator.LLMClient, "generate") as legacy_gen,
        ):
            assert deduplicator.check_duplicate_with_llm("键值缓存加速", concepts) is True
        legacy_gen.assert_not_called()

        sent_criteria = captured[0]["questions"]["duplicate_match"]["criteria"]
        assert len([k for k in sent_criteria if k != "none"]) <= 50
        assert "大模型推理底层" in str(captured[0]["input"]) or "大模型推理底层" in str(sent_criteria)

        # Fallback on DecisionError
        with (
            patch.object(decision_dedup, "call_decision2", side_effect=decision_dedup.DecisionError("down")),
            patch.object(deduplicator.LLMClient, "generate", return_value='{"is_duplicate": false}') as legacy_gen2,
        ):
            assert deduplicator.check_duplicate_with_llm("键值缓存加速", concepts) is False
        legacy_gen2.assert_called_once()


class TestDecisionMediaGate:
    def test_media_gate_off_makes_zero_calls(self, tmp_path, monkeypatch):
        from core.shared import article_photos

        monkeypatch.setenv("WECHAT_DECISION2_MEDIA_MODE", "off")
        photo_path = tmp_path / "p.jpg"
        photo_path.write_bytes(_make_jpeg_bytes())
        photo = SimpleNamespace(path=str(photo_path), source_url="https://example.org/1")

        with (
            patch("core.shared.gemini_decisions.call_decision2") as d2,
            patch.object(article_photos, "find_source_photo", return_value=photo),
            patch.object(article_photos, "download_image") as ai_gen,
        ):
            images, _, _ = article_photos._select_images(
                {0: "gpu server"}, tmp_path, use_ai_first=False, cover_title="算力中心", section_contexts={0: "机房散热"}
            )
        d2.assert_not_called()
        ai_gen.assert_not_called()
        assert 0 in images

    def test_media_gate_active_single_multimodal_call_drops_rejected_and_triggers_ai_fallback(
        self, tmp_path, monkeypatch
    ):
        from core.shared import article_photos, decision_media_gate

        monkeypatch.setenv("WECHAT_DECISION_API_KEY", "fake-key")
        monkeypatch.setenv("WECHAT_DECISION_METRICS_PATH", str(tmp_path / "media.jsonl"))
        monkeypatch.setenv("WECHAT_DECISION2_MEDIA_MODE", "active")

        p0 = tmp_path / "bad_offtopic.jpg"
        p1 = tmp_path / "good_relevant.jpg"
        p0.write_bytes(_make_jpeg_bytes("red"))
        p1.write_bytes(_make_jpeg_bytes("blue"))
        fallback_ai = tmp_path / "ai_fallback.jpg"
        fallback_ai.write_bytes(_make_jpeg_bytes("green"))

        photo0 = SimpleNamespace(path=str(p0), source_url="https://example.org/0")
        photo1 = SimpleNamespace(path=str(p1), source_url="https://example.org/1")

        captured = []

        def fake_transport(url, headers, payload, timeout):
            captured.append(payload)
            return {
                "answers": {
                    "slot_0": {
                        "type": "choice",
                        "choice": "off_topic",
                        "probabilities": {"relevant": 0.05, "off_topic": 0.90, "watermarked_or_junk": 0.05},
                        "confidence": 0.90,
                    },
                    "slot_1": {
                        "type": "choice",
                        "choice": "relevant",
                        "probabilities": {"relevant": 0.92, "off_topic": 0.05, "watermarked_or_junk": 0.03},
                        "confidence": 0.92,
                    },
                },
                "usage": {"total_input_tokens": 550},
            }

        orig_call = decision_media_gate.call_decision2

        def wrapped(*args, **kwargs):
            kwargs.setdefault("transport", fake_transport)
            return orig_call(*args, **kwargs)

        with (
            patch.object(decision_media_gate, "call_decision2", side_effect=wrapped),
            patch.object(article_photos, "find_source_photo", side_effect=lambda kw, d: photo0 if "bad" in kw else photo1),
            patch.object(article_photos, "download_image", return_value=str(fallback_ai)) as ai_gen,
        ):
            images, _, used_ai = article_photos._select_images(
                {0: "bad slot", 1: "good slot"},
                tmp_path,
                use_ai_first=False,
                cover_title="芯片封装突破",
                section_contexts={0: "先进封装工艺", 1: "晶圆测试车间"},
                max_ai_images=1,
            )

        assert len(captured) == 1
        img_blocks = [b for b in captured[0]["input"] if isinstance(b, dict) and b.get("type") == "image"]
        assert len(img_blocks) == 2
        assert all(b["mime_type"] == "image/jpeg" and base64.b64decode(b["data"]) for b in img_blocks)
        # Slot 0 dropped -> AI fallback took over; Slot 1 kept
        ai_gen.assert_called_once()
        assert images[0] == (str(fallback_ai), None)
        assert images[1][0] == str(p1)
        assert used_ai == 1


class TestDecisionFactAndHotspots:
    def _long_clean_article(self):
        para = (
            "晶圆制造的核心瓶颈在于光刻分辨率与互连电阻控制。"
            "据公开数据，**某半导体厂**在 **2026年10月** 投产 **3纳米** 产线，"
            "首批产能为 **每月2万片**，良率达到 **82%**。"
        )
        return (
            "## 产线工艺升级\n\n"
            + (para * 8)
            + "\n\n## 成本与供应链影响\n\n"
            + (para * 8)
            + "\n\n**关注「AutoWeChat」，只讲有出处的科技门道与深度拆解。**"
        )

    def test_critic_fact_check_off_shadow_active(self, tmp_path, monkeypatch):
        from core.pipeline import critic

        monkeypatch.setenv("WECHAT_DECISION_API_KEY", "fake-key")
        monkeypatch.setenv("WECHAT_DECISION_METRICS_PATH", str(tmp_path / "fact.jsonl"))

        article = self._long_clean_article()
        fact_ctx = "公告显示该半导体厂3纳米产线将于2027年Q2才开始试产，当前良率未公布。"

        # off mode -> 0 Decision 2 calls
        monkeypatch.setenv("WECHAT_DECISION2_FACT_MODE", "off")
        with patch("core.shared.gemini_decisions.call_decision2") as d2:
            res_off = critic.evaluate_article_quality("半导体产线扩建最新进展", article, fact_context=fact_ctx)
        d2.assert_not_called()
        assert res_off["passed"] is True

        # shadow mode -> Decision 2 runs, does not deduct score
        def contradicted_high(*args, **kwargs):
            return {
                "answers": {
                    "fact_consistency": {
                        "type": "choice",
                        "choice": "contradicted",
                        "probabilities": {"supported": 0.04, "contradicted": 0.91, "insufficient": 0.05},
                        "confidence": 0.91,
                    }
                },
                "total_input_tokens": 300,
                "usage_status": "recorded",
                "usage_pending_reconciliation": False,
            }

        monkeypatch.setenv("WECHAT_DECISION2_FACT_MODE", "shadow")
        with patch.object(critic, "call_decision2", side_effect=contradicted_high):
            res_shadow = critic.evaluate_article_quality("半导体产线扩建最新进展", article, fact_context=fact_ctx)
        assert res_shadow["score"] == res_off["score"]
        assert res_shadow["passed"] is True

        # active mode with high-confidence contradiction -> deducts score & appends critic issue
        monkeypatch.setenv("WECHAT_DECISION2_FACT_MODE", "active")
        with patch.object(critic, "call_decision2", side_effect=contradicted_high):
            res_active = critic.evaluate_article_quality("半导体产线扩建最新进展", article, fact_context=fact_ctx)
        assert res_active["score"] < res_off["score"]
        assert res_active["passed"] is False
        assert any("事实" in issue or "矛盾" in issue for issue in res_active["critic_issues"])

        # active mode with low-confidence contradiction -> no deduction
        def contradicted_low(*args, **kwargs):
            return {
                "answers": {
                    "fact_consistency": {
                        "type": "choice",
                        "choice": "contradicted",
                        "probabilities": {"supported": 0.30, "contradicted": 0.45, "insufficient": 0.25},
                        "confidence": 0.45,
                    }
                },
                "total_input_tokens": 300,
                "usage_status": "recorded",
                "usage_pending_reconciliation": False,
            }

        with patch.object(critic, "call_decision2", side_effect=contradicted_low):
            res_low = critic.evaluate_article_quality("半导体产线扩建最新进展", article, fact_context=fact_ctx)
        assert res_low["score"] == res_off["score"]
        assert res_low["passed"] is True

    def test_hotspots_prefilter_off_shadow_and_active(self, tmp_path, monkeypatch):
        from core.hotspots import processor
        from core.plugins.base import HotspotItem

        monkeypatch.setenv("WECHAT_DECISION_API_KEY", "fake-key")
        monkeypatch.setenv("WECHAT_DECISION_METRICS_PATH", str(tmp_path / "hotspots.jsonl"))

        topics = [
            HotspotItem(title="某明星红毯造型上热搜", source_id="weibo"),
            HotspotItem(title="OpenAI 发布新一代推理架构技术报告", source_id="hackernews"),
            HotspotItem(title="工信部发布国产算力基础设施建设指南", source_id="politics"),
        ]

        # off mode -> 0 calls, unmodified
        monkeypatch.setenv("WECHAT_DECISION2_HOTSPOTS_MODE", "off")
        with patch("core.shared.gemini_decisions.call_decision2") as d2:
            out_off = processor.score_hotspots_with_decision2(topics)
        d2.assert_not_called()
        assert [t.title for t in out_off] == [t.title for t in topics]

        def fake_transport(url, headers, payload, timeout):
            return {
                "answers": {
                    "item_0": {
                        "type": "score",
                        "score": 0.15,
                        "probabilities": {"0": 0.88, "1": 0.10, "2": 0.02, "3": 0.00},
                        "confidence": 0.88,
                    },
                    "item_1": {
                        "type": "score",
                        "score": 2.35,
                        "probabilities": {"0": 0.00, "1": 0.05, "2": 0.55, "3": 0.40},
                        "confidence": 0.80,
                    },
                    "item_2": {
                        "type": "score",
                        "score": 2.85,
                        "probabilities": {"0": 0.00, "1": 0.00, "2": 0.15, "3": 0.85},
                        "confidence": 0.90,
                    },
                },
                "usage": {"total_input_tokens": 180},
            }

        orig_call = processor.call_decision2

        def wrapped(*args, **kwargs):
            kwargs.setdefault("transport", fake_transport)
            return orig_call(*args, **kwargs)

        # shadow mode keeps all topics in original order
        monkeypatch.setenv("WECHAT_DECISION2_HOTSPOTS_MODE", "shadow")
        with patch.object(processor, "call_decision2", side_effect=wrapped):
            out_shadow = processor.score_hotspots_with_decision2(topics)
        assert [t.title for t in out_shadow] == [t.title for t in topics]

        # active mode drops gossip (<0.8) and ranks highest tier first
        monkeypatch.setenv("WECHAT_DECISION2_HOTSPOTS_MODE", "active")
        with patch.object(processor, "call_decision2", side_effect=wrapped):
            out_active = processor.score_hotspots_with_decision2(topics)
        assert [t.title for t in out_active] == [
            "工信部发布国产算力基础设施建设指南",
            "OpenAI 发布新一代推理架构技术报告",
        ]
