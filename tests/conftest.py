"""Pytest isolation guard preventing local .env Decision 2 settings from firing live HTTP calls during tests."""
from __future__ import annotations

import os


def pytest_configure(config) -> None:
    for key, val in (
        ("WECHAT_DECISION2_DEDUP_MODE", "off"),
        ("WECHAT_DECISION2_MEDIA_MODE", "off"),
        ("WECHAT_DECISION2_FACT_MODE", "off"),
        ("WECHAT_DECISION2_HOTSPOTS_MODE", "off"),
        ("WECHAT_DECISION_GATEWAY_URL", ""),
        ("DECISION_GATEWAY_URL", ""),
        ("WECHAT_DECISION_API_KEY", ""),
        ("WECHAT_DECISION_PROXY_SECRET", ""),
    ):
        os.environ[key] = val
