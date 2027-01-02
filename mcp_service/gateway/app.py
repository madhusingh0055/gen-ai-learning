"""Application-level MCP Gateway orchestrating auth, authz, routing, timeouts, tracing & audit."""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, Awaitable, Callable

from mcp_service.gateway.policy import GatewayPolicy
from mcp_service.gateway.registry import MCPServerRegistry, build_default_registry
from mcp_service.gateway.routing import ToolRouter, ToolRoutingError
from mcp_service.observability.audit import DEFAULT_AUDIT_LOGGER, AuditLogger
from mcp_service.observability.metrics import DEFAULT_METRICS, MetricsRegistry
from mcp_service.observability.tracing import DEFAULT_TRACE_STORE, TraceStore, start_span
from mcp_service.security.authentication import AuthenticatedPrincipal, extract_principal_from_header
from mcp_service.security.authorization import (
    AuthorizationError,
    authorize_tool_call,
    enforce_output_limit,
)
from mcp_service.security.token_validation import DEV_AUDIENCE, DEV_ISSUER, AuthError

ToolExecutor = Callable[[str, str, dict[str, Any]], Awaitable[Any]]


async def _default_stdio_executor(server_id: str, tool_name: str, arguments: dict[str, Any]) -> Any:
    """Execute a tool against the matching local CloudDesk FastMCP server over STDIO."""
    from mcp_service.clients.multi_server_client import build_default_server_connections
    from mcp_service.clients.stdio_client import _format_tool_result
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    conns = build_default_server_connections()
    cfg = conns[server_id]
    params = StdioServerParameters(
        command=cfg["command"],
        args=cfg["args"],
        cwd=cfg.get("cwd"),
        env=cfg.get("env"),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            res = await session.call_tool(tool_name, arguments=arguments)
            return _format_tool_result(res)


class MCPGateway:
    """Lightweight orchestration gateway (does not weaken downstream authorization)."""

    def __init__(
        self,
        *,
        registry: MCPServerRegistry | None = None,
        policy: GatewayPolicy | None = None,
        executor: ToolExecutor | None = None,
        trace_store: TraceStore = DEFAULT_TRACE_STORE,
        metrics: MetricsRegistry = DEFAULT_METRICS,
        audit_logger: AuditLogger = DEFAULT_AUDIT_LOGGER,
        expected_audience: str = DEV_AUDIENCE,
        expected_issuer: str = DEV_ISSUER,
        jwt_secret: str | None = None,
    ) -> None:
        self.registry = registry or build_default_registry()
        self.policy = policy or GatewayPolicy()
        self.router = ToolRouter(self.registry, reject_ambiguous=self.policy.reject_ambiguous_tool_names)
        self.executor = executor or _default_stdio_executor
        self.trace_store = trace_store
        self.metrics = metrics
        self.audit_logger = audit_logger
        self.expected_audience = expected_audience
        self.expected_issuer = expected_issuer
        self.jwt_secret = jwt_secret

    def list_servers(self) -> list[dict[str, Any]]:
        return [s.model_dump() for s in self.registry.list_all()]

    def list_tools(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for s in self.registry.list_all():
            for t in s.tools:
                out.append({"server_id": s.server_id, "tool": t, "qualified_name": f"{s.server_id}.{t}"})
        return out

    async def invoke_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        server_id: str | None = None,
        authorization_header: str | None = None,
        principal: AuthenticatedPrincipal | None = None,
        agent_name: str | None = None,
        request_id: str | None = None,
        correlation_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        req_id = request_id or uuid.uuid4().hex[:12]
        corr_id = correlation_id or req_id
        args = dict(arguments or {})
        timeout = timeout_seconds if timeout_seconds is not None else self.policy.default_timeout_seconds
        t0 = time.perf_counter()

        # 1. Authentication
        active_principal = principal
        if self.policy.require_authentication and active_principal is None:
            try:
                active_principal = extract_principal_from_header(
                    authorization_header,
                    expected_audience=self.expected_audience,
                    expected_issuer=self.expected_issuer,
                    secret=self.jwt_secret,
                )
            except AuthError as exc:
                self.audit_logger.log(
                    request_id=req_id,
                    correlation_id=corr_id,
                    actor="unauthenticated",
                    server=server_id or "unknown",
                    tool=tool_name,
                    decision="denied",
                    reason=exc.code,
                )
                self.metrics.record(server_id or "unknown", tool_name, "auth_error", 0.0)
                return {
                    "ok": False,
                    "request_id": req_id,
                    "correlation_id": corr_id,
                    "status_code": exc.status_code,
                    "error_code": exc.code,
                    "error": exc.message,
                }

        actor = active_principal.subject if active_principal else "anonymous"

        # 2. Routing (rejects unknown / duplicate ambiguous tool names)
        try:
            resolved_server, bare_tool = self.router.resolve(tool_name, server_id=server_id)
        except ToolRoutingError as exc:
            self.audit_logger.log(
                request_id=req_id,
                correlation_id=corr_id,
                actor=actor,
                server=server_id or "unknown",
                tool=tool_name,
                decision="denied",
                reason=exc.code,
            )
            return {
                "ok": False,
                "request_id": req_id,
                "correlation_id": corr_id,
                "status_code": exc.status_code,
                "error_code": exc.code,
                "error": exc.message,
            }

        # 3. Authorization (scopes, ownership, approval-required write guard)
        if self.policy.enforce_tool_permissions and active_principal is not None:
            try:
                authorize_tool_call(
                    active_principal,
                    bare_tool,
                    args,
                    allow_approved_write=self.policy.allow_autonomous_writes,
                )
            except AuthorizationError as exc:
                decision = "approval_required" if exc.code == "approval_required" else "denied"
                self.audit_logger.log(
                    request_id=req_id,
                    correlation_id=corr_id,
                    actor=actor,
                    server=resolved_server,
                    tool=bare_tool,
                    decision=decision,
                    reason=exc.code,
                )
                self.metrics.record(resolved_server, bare_tool, decision, 0.0)
                return {
                    "ok": False,
                    "request_id": req_id,
                    "correlation_id": corr_id,
                    "server": resolved_server,
                    "tool": bare_tool,
                    "status_code": exc.status_code,
                    "error_code": exc.code,
                    "error": exc.message,
                }

        # 4. Execute with timeout, tracing, output limit & audit
        with start_span(
            request_id=req_id,
            correlation_id=corr_id,
            server=resolved_server,
            tool=bare_tool,
            agent_name=agent_name,
            attributes={"arg_keys": sorted(args.keys())},
            store=self.trace_store,
        ) as span:
            try:
                raw_result = await asyncio.wait_for(
                    self.executor(resolved_server, bare_tool, args),
                    timeout=timeout,
                )
                bounded = enforce_output_limit(raw_result, max_chars=self.policy.max_output_chars)
                dur = round((time.perf_counter() - t0) * 1000.0, 2)
                self.metrics.record(resolved_server, bare_tool, "ok", dur)
                self.audit_logger.log(
                    request_id=req_id,
                    correlation_id=corr_id,
                    actor=actor,
                    server=resolved_server,
                    tool=bare_tool,
                    decision="allowed",
                    metadata={"duration_ms": dur},
                )
                return {
                    "ok": True,
                    "request_id": req_id,
                    "correlation_id": corr_id,
                    "server": resolved_server,
                    "tool": bare_tool,
                    "duration_ms": dur,
                    "result": bounded,
                }
            except asyncio.TimeoutError:
                span.status = "timeout"
                span.error_category = "TimeoutError"
                dur = round((time.perf_counter() - t0) * 1000.0, 2)
                self.metrics.record(resolved_server, bare_tool, "timeout", dur)
                self.audit_logger.log(
                    request_id=req_id,
                    correlation_id=corr_id,
                    actor=actor,
                    server=resolved_server,
                    tool=bare_tool,
                    decision="error",
                    reason="timeout",
                )
                return {
                    "ok": False,
                    "request_id": req_id,
                    "correlation_id": corr_id,
                    "server": resolved_server,
                    "tool": bare_tool,
                    "status_code": 504,
                    "error_code": "tool_timeout",
                    "error": f"Tool '{bare_tool}' timed out after {timeout}s.",
                }
            except Exception as exc:
                span.status = "error"
                span.error_category = type(exc).__name__
                dur = round((time.perf_counter() - t0) * 1000.0, 2)
                self.metrics.record(resolved_server, bare_tool, "error", dur)
                self.audit_logger.log(
                    request_id=req_id,
                    correlation_id=corr_id,
                    actor=actor,
                    server=resolved_server,
                    tool=bare_tool,
                    decision="error",
                    reason=type(exc).__name__,
                )
                return {
                    "ok": False,
                    "request_id": req_id,
                    "correlation_id": corr_id,
                    "server": resolved_server,
                    "tool": bare_tool,
                    "status_code": 502,
                    "error_code": "tool_execution_error",
                    "error": f"Tool execution failed: {type(exc).__name__}.",
                }
