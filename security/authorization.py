"""Deterministic authorization service (ownership, RBAC, tool/resource/action checks)."""

from __future__ import annotations

from security.config import ROLE_PERMISSIONS
from security.schemas import SecurityPrincipal


class SecurityAuthorizationError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 403) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def effective_permissions(principal: SecurityPrincipal) -> set[str]:
    perms = set(principal.scopes)
    for role in principal.roles:
        perms |= ROLE_PERMISSIONS.get(role, set())
    return perms


def check_permission(principal: SecurityPrincipal, required_permission: str) -> None:
    if principal.is_admin:
        return
    perms = effective_permissions(principal)
    if "*" in perms or required_permission in perms:
        return
    raise SecurityAuthorizationError(
        "insufficient_permission",
        f"Principal '{principal.subject}' lacks permission '{required_permission}'.",
    )


def check_customer_ownership(principal: SecurityPrincipal, target_customer_id: str | None) -> None:
    if target_customer_id is None or principal.is_admin:
        return
    if not principal.customer_id:
        raise SecurityAuthorizationError("missing_customer_binding", "Principal is not bound to any customer.")
    if str(target_customer_id).strip() != principal.customer_id:
        raise SecurityAuthorizationError(
            "cross_customer_denied",
            f"Customer '{principal.customer_id}' cannot access records belonging to '{target_customer_id}'.",
        )


def authorize_action(
    principal: SecurityPrincipal,
    *,
    permission: str,
    target_customer_id: str | None = None,
) -> None:
    check_permission(principal, permission)
    check_customer_ownership(principal, target_customer_id)
