"""
In-process Graphiti native API wrapper.

Used when running without an external Graphiti REST service.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Optional


class GraphitiNativeError(RuntimeError):
    """Raised when Graphiti native mode fails."""


def _parse_ts(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    text = str(value or "").strip()
    if not text:
        return datetime.now(timezone.utc)
    try:
        # Accept "Z" suffix
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        return datetime.fromisoformat(text)
    except Exception:
        return datetime.now(timezone.utc)


def _run_coro_safely(coro):
    """Run coroutine from sync context; skip when loop already running."""
    try:
        asyncio.get_running_loop()
        return None
    except RuntimeError:
        return asyncio.run(coro)


class GraphitiNativeTool:
    """
    Standard wrapper over graphiti_core used by local REST facade.
    """

    _init_lock = Lock()
    _graphiti = None
    _episode_type_text = None
    _ready = False
    _import_error: Optional[str] = None
    _init_error: Optional[str] = None

    @classmethod
    def ensure_ready(cls, neo4j_uri: str, neo4j_user: str, neo4j_password: str):
        with cls._init_lock:
            if cls._ready:
                return
            if cls._import_error or cls._init_error:
                raise GraphitiNativeError(cls._import_error or cls._init_error or "Graphiti native unavailable")
            try:
                from graphiti_core import Graphiti  # type: ignore
                from graphiti_core.nodes import EpisodeType  # type: ignore
            except Exception as e:
                cls._import_error = (
                    f"graphiti_core import failed: {e}. "
                    "Install it in backend env, e.g. `uv add graphiti-core`."
                )
                raise GraphitiNativeError(cls._import_error) from e

            try:
                cls._graphiti = Graphiti(neo4j_uri, neo4j_user, neo4j_password)
                cls._episode_type_text = getattr(EpisodeType, "text", None) or getattr(EpisodeType, "message", None)
                _run_coro_safely(cls._graphiti.build_indices_and_constraints())
                cls._ready = True
            except Exception as e:
                cls._init_error = f"Graphiti native init failed: {e}"
                raise GraphitiNativeError(cls._init_error) from e

    @classmethod
    def healthcheck(cls, neo4j_uri: str, neo4j_user: str, neo4j_password: str) -> dict[str, Any]:
        cls.ensure_ready(neo4j_uri, neo4j_user, neo4j_password)
        return {"status": "ok", "mode": "native"}

    @classmethod
    def add_messages(
        cls,
        *,
        neo4j_uri: str,
        neo4j_user: str,
        neo4j_password: str,
        group_id: str,
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        cls.ensure_ready(neo4j_uri, neo4j_user, neo4j_password)
        if not cls._graphiti or not cls._episode_type_text:
            raise GraphitiNativeError("Graphiti native not ready")

        count = 0
        for msg in messages or []:
            if not isinstance(msg, dict):
                continue
            content = str(msg.get("content", "") or "")
            if not content.strip():
                continue
            msg_uuid = str(msg.get("uuid") or "")
            name = str(msg.get("name") or f"{group_id}:{msg_uuid}" if msg_uuid else f"{group_id}:episode")
            source_description = str(msg.get("source_description") or f"MiroFish graph {group_id}")
            reference_time = _parse_ts(msg.get("timestamp"))
            _run_coro_safely(
                cls._graphiti.add_episode(
                    name=name,
                    episode_body=content,
                    source_description=source_description,
                    reference_time=reference_time,
                    source=cls._episode_type_text,
                )
            )
            count += 1

        return {"status": "ok", "mode": "native", "group_id": group_id, "accepted": count}
