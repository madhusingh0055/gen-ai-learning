"""CloudDesk Knowledge MCP Server.

Tools:
- search_knowledge(query, top_k=3)
- retrieve_policy(topic)
- search_troubleshooting_docs(query, top_k=3)
- read_support_doc(relative_path)  [MCP Roots + independent traversal guard]
- summarize_article_via_sampling(article_text, user_consented=False)  [MCP Sampling]

Resources:
- policy://refunds
- policy://subscriptions
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import Context, FastMCP

from mcp_service.advanced.notifications import notify_resource_list_changed
from mcp_service.advanced.roots import (
    DEFAULT_SUPPORT_DOCS_ROOT,
    list_declared_roots,
    read_scoped_support_document,
)
from mcp_service.advanced.sampling import SamplingPolicy, request_article_summary
from mcp_service.advanced.structured_outputs import KnowledgeHit, PolicyDocument
from mcp_service.config import logger
from mcp_service.resources.policies import (
    KNOWLEDGE_DIR,
    get_refund_policy_resource,
    get_subscription_policy_resource,
)
from mcp_service.security.authentication import LocalDevTokenVerifier, build_auth_settings
from mcp_service.security.authorization import sanitize_untrusted_text

_WORD_RE = re.compile(r"[A-Za-z0-9_-]{2,}")


def _tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in _WORD_RE.finditer(text or "")]


def _search_files(query: str, directories: list[Path], *, top_k: int = 3, filter_prefix: str = "") -> list[KnowledgeHit]:
    q_tokens = set(_tokenize(query))
    if not q_tokens:
        return []
    hits: list[KnowledgeHit] = []
    for base in directories:
        if not base.exists():
            continue
        for path in sorted(base.iterdir()):
            if not path.is_file() or path.suffix.lower() not in (".md", ".txt"):
                continue
            if filter_prefix and filter_prefix not in path.stem.lower():
                continue
            raw = path.read_text(encoding="utf-8", errors="replace")
            sanitized = sanitize_untrusted_text(raw, max_chars=2500)
            doc_tokens = _tokenize(path.stem + " " + sanitized["text"])
            if not doc_tokens:
                continue
            overlap = sum(1 for t in q_tokens if t in doc_tokens)
            # Boost exact identifier matches (e.g. ERR-401, PAY-102)
            exact_boost = sum(1.0 for t in q_tokens if ("-" in t or "_" in t) and t in raw.lower())
            score = round((overlap + exact_boost) / max(len(q_tokens), 1), 4)
            if score > 0:
                hits.append(
                    KnowledgeHit(
                        document_id=path.stem,
                        title=path.stem.replace("_", " ").title(),
                        category="troubleshooting" if "troubleshoot" in path.stem.lower() or "err_" in path.stem.lower() else "policy",
                        snippet=sanitized["text"][:450].strip(),
                        score=score,
                        untrusted_data=True,
                        injection_warnings=sanitized["injection_warnings"],
                    )
                )
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[: max(1, min(top_k, 10))]


def create_knowledge_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8013,
    require_auth: bool = False,
) -> FastMCP:
    kwargs: dict[str, Any] = {"host": host, "port": port}
    if require_auth:
        resource_url = f"http://{host}:{port}/mcp"
        kwargs["token_verifier"] = LocalDevTokenVerifier(expected_audience=resource_url)
        kwargs["auth"] = build_auth_settings(
            resource_server_url=resource_url,
            required_scopes=["knowledge:read"],
        )
    server = FastMCP("CloudDesk Knowledge MCP", **kwargs)

    @server.resource("policy://refunds")
    def refund_policy() -> str:
        """CloudDesk synthetic refund policy reference document."""
        return get_refund_policy_resource()

    @server.resource("policy://subscriptions")
    def subscription_policy() -> str:
        """CloudDesk synthetic subscription policy reference document."""
        return get_subscription_policy_resource()

    @server.tool(structured_output=True)
    def search_knowledge(query: str, top_k: int = 3) -> list[KnowledgeHit]:
        """Search CloudDesk policy and support documents (read-only)."""
        return _search_files(query, [KNOWLEDGE_DIR, DEFAULT_SUPPORT_DOCS_ROOT], top_k=top_k)

    @server.tool(structured_output=True)
    def retrieve_policy(topic: str) -> PolicyDocument:
        """Retrieve a named CloudDesk policy ('refunds' or 'subscriptions')."""
        t = topic.strip().lower()
        if "refund" in t or "billing" in t or "duplicate" in t:
            raw = get_refund_policy_resource()
            sanitized = sanitize_untrusted_text(raw, max_chars=4000)
            return PolicyDocument(
                uri="policy://refunds",
                title="Refund & Billing Policy",
                content=sanitized["text"],
                injection_warnings=sanitized["injection_warnings"],
            )
        if "sub" in t or "plan" in t or "cancel" in t or "upgrade" in t:
            raw = get_subscription_policy_resource()
            sanitized = sanitize_untrusted_text(raw, max_chars=4000)
            return PolicyDocument(
                uri="policy://subscriptions",
                title="Subscription Policy",
                content=sanitized["text"],
                injection_warnings=sanitized["injection_warnings"],
            )
        raise ValueError(f"Unknown policy topic '{topic}'. Use 'refunds' or 'subscriptions'.")

    @server.tool(structured_output=True)
    def search_troubleshooting_docs(query: str, top_k: int = 3) -> list[KnowledgeHit]:
        """Search troubleshooting articles and error-code guides (read-only)."""
        return _search_files(query, [DEFAULT_SUPPORT_DOCS_ROOT, KNOWLEDGE_DIR], top_k=top_k)

    @server.tool()
    async def read_support_doc(relative_path: str, ctx: Context) -> dict[str, Any]:
        """Read a support doc scoped to docs/customer_support/ and client-declared MCP roots."""
        declared = await list_declared_roots(ctx)
        res = read_scoped_support_document(
            relative_path,
            declared_roots=declared or None,
            allowed_base_dir=DEFAULT_SUPPORT_DOCS_ROOT,
        )
        res["declared_roots_count"] = len(declared)
        return res

    @server.tool()
    async def summarize_article_via_sampling(
        article_text: str,
        ctx: Context,
        user_consented: bool = False,
        max_tokens: int = 150,
    ) -> dict[str, Any]:
        """Request an article summary through client-side MCP sampling (never calls LLM directly)."""
        policy = SamplingPolicy(max_tokens=max(1, min(max_tokens, 512)), require_user_consent=True)
        return await request_article_summary(ctx, article_text, policy=policy, user_consented=user_consented)

    @server.tool()
    async def trigger_resource_list_changed_demo(ctx: Context) -> dict[str, Any]:
        """Emit an official notifications/resources/list_changed notification."""
        sent = await notify_resource_list_changed(ctx)
        return {"notification": "notifications/resources/list_changed", "sent": sent}

    return server


mcp = create_knowledge_server()


def main() -> None:
    parser = argparse.ArgumentParser(description="CloudDesk Knowledge MCP Server")
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8013)
    parser.add_argument("--require-auth", action="store_true")
    args = parser.parse_args()

    if args.transport == "streamable-http":
        if args.host not in ("127.0.0.1", "localhost"):
            raise ValueError("Development MCP HTTP server must bind to localhost/127.0.0.1 only.")
        srv = create_knowledge_server(host=args.host, port=args.port, require_auth=args.require_auth)
        logger.info("Starting Knowledge MCP HTTP on http://%s:%d/mcp (auth=%s)", args.host, args.port, args.require_auth)
        srv.run(transport="streamable-http")
    else:
        logger.info("Starting Knowledge MCP on STDIO")
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
