"""
Graphiti REST proxy APIs + Swagger docs.
"""

from __future__ import annotations

import json
from typing import Any

from flask import Response, jsonify, request

from . import graphiti_bp
from ..config import Config
from ..utils.logger import get_logger
from zep_cloud.graphiti_native_tool import GraphitiNativeError, GraphitiNativeTool
from zep_cloud.graphiti_rest_tool import GraphitiRestError, GraphitiRestTool

logger = get_logger("mirofish.api.graphiti")


def _client() -> GraphitiRestTool:
    return GraphitiRestTool(
        base_url=Config.GRAPHITI_REST_URL,
        timeout=Config.GRAPHITI_REST_TIMEOUT,
        api_key=Config.GRAPHITI_REST_API_KEY,
    )


def _native_mode() -> bool:
    return str(getattr(Config, "GRAPHITI_API_MODE", "native")).strip().lower() == "native"


def _native_not_supported(endpoint: str):
    return jsonify({
        "success": False,
        "error": f"Endpoint '{endpoint}' is not implemented in native mode yet.",
        "mode": "native",
        "hint": "Switch GRAPHITI_API_MODE=proxy to forward this endpoint to external Graphiti REST.",
    }), 501


def _json_payload() -> dict[str, Any]:
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def _proxy_error(err: Exception, status: int = 502):
    logger.warning("Graphiti proxy failed: %s", err)
    native_hint = "Ensure graphiti_core is installed in backend env (e.g. `uv add graphiti-core`)."
    proxy_hint = "Ensure Graphiti service is running and reachable from backend."
    return jsonify({
        "success": False,
        "error": str(err),
        "graphiti_mode": "native" if _native_mode() else "proxy",
        "graphiti_rest_url": Config.GRAPHITI_REST_URL,
        "hint": native_hint if _native_mode() else proxy_hint,
    }), status


@graphiti_bp.route("/healthcheck", methods=["GET"])
def graphiti_healthcheck():
    try:
        if _native_mode():
            return jsonify(
                GraphitiNativeTool.healthcheck(
                    neo4j_uri=Config.NEO4J_URI,
                    neo4j_user=Config.NEO4J_USER,
                    neo4j_password=Config.NEO4J_PASSWORD,
                )
            )
        return jsonify(_client().healthcheck())
    except GraphitiNativeError as e:
        return _proxy_error(e, status=503)
    except Exception as e:
        return _proxy_error(e)


@graphiti_bp.route("/messages", methods=["POST"])
def graphiti_messages():
    try:
        body = _json_payload()
        group_id = str(body.get("group_id", "")).strip()
        messages = body.get("messages", [])
        if not group_id:
            return jsonify({"success": False, "error": "group_id is required"}), 400
        if not isinstance(messages, list):
            return jsonify({"success": False, "error": "messages must be an array"}), 400
        if _native_mode():
            return jsonify(
                GraphitiNativeTool.add_messages(
                    neo4j_uri=Config.NEO4J_URI,
                    neo4j_user=Config.NEO4J_USER,
                    neo4j_password=Config.NEO4J_PASSWORD,
                    group_id=group_id,
                    messages=messages,
                )
            )
        return jsonify(_client().add_messages(group_id=group_id, messages=messages))
    except GraphitiNativeError as e:
        return _proxy_error(e, status=503)
    except Exception as e:
        return _proxy_error(e)


@graphiti_bp.route("/search", methods=["POST"])
def graphiti_search():
    try:
        if _native_mode():
            return _native_not_supported("/search")
        return jsonify(_client().search(_json_payload()))
    except Exception as e:
        return _proxy_error(e)


@graphiti_bp.route("/clear", methods=["POST"])
def graphiti_clear():
    try:
        if _native_mode():
            return _native_not_supported("/clear")
        return jsonify(_client().clear(_json_payload()))
    except Exception as e:
        return _proxy_error(e)


@graphiti_bp.route("/entity-node", methods=["POST"])
def graphiti_entity_node():
    try:
        if _native_mode():
            return _native_not_supported("/entity-node")
        return jsonify(_client().add_entity_node(_json_payload()))
    except Exception as e:
        return _proxy_error(e)


@graphiti_bp.route("/entity-edge/<edge_uuid>", methods=["GET"])
def graphiti_get_entity_edge(edge_uuid: str):
    try:
        if _native_mode():
            return _native_not_supported("/entity-edge/{edge_uuid}")
        return jsonify(_client().get_entity_edge(edge_uuid=edge_uuid))
    except Exception as e:
        return _proxy_error(e)


@graphiti_bp.route("/entity-edge/<edge_uuid>", methods=["DELETE"])
def graphiti_delete_entity_edge(edge_uuid: str):
    try:
        if _native_mode():
            return _native_not_supported("/entity-edge/{edge_uuid}")
        return jsonify(_client().delete_entity_edge(edge_uuid=edge_uuid))
    except GraphitiRestError as e:
        return _proxy_error(e)
    except Exception as e:
        return _proxy_error(e)


@graphiti_bp.route("/episodes/<group_id>", methods=["GET"])
def graphiti_get_episodes(group_id: str):
    try:
        if _native_mode():
            return _native_not_supported("/episodes/{group_id}")
        last_n = request.args.get("last_n", default=10, type=int)
        return jsonify(_client().get_episodes(group_id=group_id, last_n=last_n))
    except Exception as e:
        return _proxy_error(e)


@graphiti_bp.route("/episode/<episode_uuid>", methods=["GET"])
def graphiti_get_episode(episode_uuid: str):
    try:
        if _native_mode():
            return _native_not_supported("/episode/{episode_uuid}")
        return jsonify(_client().get_episode(episode_uuid=episode_uuid))
    except Exception as e:
        return _proxy_error(e)


@graphiti_bp.route("/get-memory/<group_id>", methods=["GET"])
def graphiti_get_memory(group_id: str):
    try:
        if _native_mode():
            return _native_not_supported("/get-memory/{group_id}")
        return jsonify(_client().get_memory(group_id=group_id))
    except Exception as e:
        return _proxy_error(e)


@graphiti_bp.route("/proxy/<path:subpath>", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
def graphiti_proxy_any(subpath: str):
    """
    Generic proxy for unwrapped Graphiti endpoints.
    """
    try:
        if _native_mode():
            return _native_not_supported("/proxy/{subpath}")
        method = request.method.upper()
        params = request.args.to_dict(flat=True)
        payload = request.get_json(silent=True) if method in ("POST", "PUT", "PATCH", "DELETE") else None
        data = _client().request(
            method=method,
            path=f"/{subpath}",
            params=params or None,
            payload=payload,
            expected_status=None,
        )
        return jsonify(data)
    except Exception as e:
        return _proxy_error(e)


@graphiti_bp.route("/openapi.json", methods=["GET"])
def graphiti_openapi():
    base = request.host_url.rstrip("/") + "/api/graphiti"
    spec = {
        "openapi": "3.0.3",
        "info": {
            "title": "MiroFish Graphiti REST Proxy API",
            "version": "1.0.0",
            "description": (
                "Graphiti API facade. "
                "native mode: in-process graphiti_core wrapper; "
                "proxy mode: forward to GRAPHITI_REST_URL."
            ),
        },
        "servers": [{"url": base}],
        "paths": {
            "/healthcheck": {"get": {"summary": "Graphiti healthcheck", "responses": {"200": {"description": "OK"}}}},
            "/messages": {"post": {"summary": "Add messages", "responses": {"200": {"description": "OK"}}}},
            "/search": {"post": {"summary": "Search graph", "responses": {"200": {"description": "OK"}}}},
            "/clear": {"post": {"summary": "Clear graph data", "responses": {"200": {"description": "OK"}}}},
            "/entity-node": {"post": {"summary": "Add entity node", "responses": {"200": {"description": "OK"}}}},
            "/entity-edge/{edge_uuid}": {
                "get": {
                    "summary": "Get entity edge",
                    "parameters": [{"name": "edge_uuid", "in": "path", "required": True, "schema": {"type": "string"}}],
                    "responses": {"200": {"description": "OK"}},
                },
                "delete": {
                    "summary": "Delete entity edge",
                    "parameters": [{"name": "edge_uuid", "in": "path", "required": True, "schema": {"type": "string"}}],
                    "responses": {"200": {"description": "Deleted"}},
                },
            },
            "/episodes/{group_id}": {
                "get": {
                    "summary": "Get episodes by group",
                    "parameters": [
                        {"name": "group_id", "in": "path", "required": True, "schema": {"type": "string"}},
                        {"name": "last_n", "in": "query", "required": False, "schema": {"type": "integer"}},
                    ],
                    "responses": {"200": {"description": "OK"}},
                }
            },
            "/episode/{episode_uuid}": {
                "get": {
                    "summary": "Get one episode",
                    "parameters": [
                        {"name": "episode_uuid", "in": "path", "required": True, "schema": {"type": "string"}}
                    ],
                    "responses": {"200": {"description": "OK"}},
                }
            },
            "/get-memory/{group_id}": {
                "get": {
                    "summary": "Get memory for group",
                    "parameters": [
                        {"name": "group_id", "in": "path", "required": True, "schema": {"type": "string"}}
                    ],
                    "responses": {"200": {"description": "OK"}},
                }
            },
            "/proxy/{subpath}": {
                "get": {
                    "summary": "Generic proxy GET",
                    "parameters": [{"name": "subpath", "in": "path", "required": True, "schema": {"type": "string"}}],
                    "responses": {"200": {"description": "OK"}},
                },
                "post": {
                    "summary": "Generic proxy POST",
                    "parameters": [{"name": "subpath", "in": "path", "required": True, "schema": {"type": "string"}}],
                    "responses": {"200": {"description": "OK"}},
                },
                "put": {
                    "summary": "Generic proxy PUT",
                    "parameters": [{"name": "subpath", "in": "path", "required": True, "schema": {"type": "string"}}],
                    "responses": {"200": {"description": "OK"}},
                },
                "patch": {
                    "summary": "Generic proxy PATCH",
                    "parameters": [{"name": "subpath", "in": "path", "required": True, "schema": {"type": "string"}}],
                    "responses": {"200": {"description": "OK"}},
                },
                "delete": {
                    "summary": "Generic proxy DELETE",
                    "parameters": [{"name": "subpath", "in": "path", "required": True, "schema": {"type": "string"}}],
                    "responses": {"200": {"description": "OK"}},
                },
            },
        },
    }
    return jsonify(spec)


@graphiti_bp.route("/docs", methods=["GET"])
def graphiti_swagger_ui():
    spec_url = request.host_url.rstrip("/") + "/api/graphiti/openapi.json"
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Graphiti API Docs</title>
  <link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5/swagger-ui.css" />
</head>
<body>
  <div id="swagger-ui"></div>
  <script src="https://unpkg.com/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
  <script>
    window.ui = SwaggerUIBundle({{
      url: {json.dumps(spec_url)},
      dom_id: '#swagger-ui',
      deepLinking: true,
      presets: [SwaggerUIBundle.presets.apis],
      layout: "BaseLayout"
    }});
  </script>
</body>
</html>"""
    return Response(html, mimetype="text/html")
