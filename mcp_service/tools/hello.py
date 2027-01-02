"""Milestone 1: Minimal Hello World MCP tool."""

from __future__ import annotations


def say_hello(name: str) -> str:
    """Return a friendly greeting from CloudDesk MCP."""
    clean = name.strip()
    if not clean:
        raise ValueError("name cannot be empty.")
    return f"Hello {clean}, I am CloudDesk MCP!"
