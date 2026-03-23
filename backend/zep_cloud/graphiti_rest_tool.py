"""
Graphiti REST tool wrapper.

Encapsulates Graphiti's HTTP API into a single reusable client so callers no
longer depend on graphiti_core python package internals.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Optional
from urllib import error, parse, request


class GraphitiRestError(RuntimeError):
    """Raised when Graphiti REST API returns an error or is unreachable."""


class GraphitiRestTool:
    """Standard HTTP REST tool for Graphiti APIs."""

    def __init__(self, base_url: str, timeout: float = 15.0, api_key: Optional[str] = None):
        self.base_url = (base_url or "").rstrip("/")
        self.timeout = float(timeout)
        self.api_key = api_key

    def _make_headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _json_default(value: Any):
        if isinstance(value, datetime):
            return value.isoformat()
        return str(value)

    def request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[dict[str, Any]] = None,
        payload: Optional[dict[str, Any]] = None,
        expected_status: tuple[int, ...] = (200,),
    ) -> Any:
        """Low-level request method for any Graphiti endpoint."""
        if not self.base_url:
            raise GraphitiRestError("GRAPHITI_REST_URL is empty")

        url = f"{self.base_url}{path if path.startswith('/') else '/' + path}"
        if params:
            query = parse.urlencode({k: v for k, v in params.items() if v is not None})
            if query:
                url = f"{url}?{query}"

        body: Optional[bytes] = None
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False, default=self._json_default).encode("utf-8")

        req = request.Request(
            url=url,
            data=body,
            headers=self._make_headers(),
            method=method.upper(),
        )

        try:
            with request.urlopen(req, timeout=self.timeout) as resp:
                status = int(getattr(resp, "status", 200))
                raw = resp.read() or b""
                text = raw.decode("utf-8", errors="replace").strip()
                if status not in expected_status:
                    raise GraphitiRestError(
                        f"Graphiti REST unexpected status={status} path={path} body={text[:400]}"
                    )
                if not text:
                    return {}
                try:
                    return json.loads(text)
                except Exception:
                    return {"raw": text}
        except error.HTTPError as e:
            err_body = ""
            try:
                err_body = (e.read() or b"").decode("utf-8", errors="replace")
            except Exception:
                err_body = str(e)
            raise GraphitiRestError(
                f"Graphiti REST HTTPError status={getattr(e, 'code', 'unknown')} "
                f"path={path} body={err_body[:400]}"
            ) from e
        except error.URLError as e:
            raise GraphitiRestError(f"Graphiti REST unreachable path={path}: {e}") from e

    # ===== Graphiti REST API wrappers =====

    def healthcheck(self) -> Any:
        return self.request("GET", "/healthcheck", expected_status=(200,))

    def add_messages(self, group_id: str, messages: list[dict[str, Any]]) -> Any:
        payload = {"group_id": group_id, "messages": messages or []}
        return self.request("POST", "/messages", payload=payload, expected_status=(200, 201, 202))

    def add_text_episode(
        self,
        *,
        group_id: str,
        episode_uuid: str,
        text: str,
        name: str,
        source_description: str,
        role: str = "mirofish",
        role_type: str = "user",
        timestamp: Optional[str] = None,
    ) -> Any:
        message = {
            "uuid": episode_uuid,
            "name": name,
            "role": role,
            "role_type": role_type,
            "content": text,
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
            "source_description": source_description,
        }
        return self.add_messages(group_id=group_id, messages=[message])

    def add_entity_node(self, payload: dict[str, Any]) -> Any:
        return self.request("POST", "/entity-node", payload=payload, expected_status=(200, 201, 202))

    def clear(self, payload: Optional[dict[str, Any]] = None) -> Any:
        return self.request("POST", "/clear", payload=payload or {}, expected_status=(200, 201, 202))

    def search(self, payload: dict[str, Any]) -> Any:
        return self.request("POST", "/search", payload=payload, expected_status=(200,))

    def get_entity_edge(self, edge_uuid: str) -> Any:
        return self.request("GET", f"/entity-edge/{edge_uuid}", expected_status=(200,))

    def delete_entity_edge(self, edge_uuid: str) -> Any:
        return self.request("DELETE", f"/entity-edge/{edge_uuid}", expected_status=(200, 202, 204))

    def get_episodes(self, group_id: str, last_n: int = 10) -> Any:
        return self.request(
            "GET",
            f"/episodes/{group_id}",
            params={"last_n": int(last_n)},
            expected_status=(200,),
        )

    def get_episode(self, episode_uuid: str) -> Any:
        return self.request("GET", f"/episode/{episode_uuid}", expected_status=(200,))

    def get_memory(self, group_id: str) -> Any:
        return self.request("GET", f"/get-memory/{group_id}", expected_status=(200,))
