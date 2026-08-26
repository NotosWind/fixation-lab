"""Langfuse tracing, optional by construction.

With keys present each graph node becomes a span and the LLM calls inside it are
attributed to it, so the token split between the static system block and the
volatile user block is observable rather than asserted. With no keys the
decorator is the identity function: nothing in the test path depends on a
network service being reachable.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from functools import wraps
from typing import TypeVar

F = TypeVar("F", bound=Callable)


def _langfuse_enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def traced(name: str) -> Callable[[F], F]:
    if not _langfuse_enabled():
        def passthrough(func: F) -> F:
            return func

        return passthrough

    try:
        from langfuse import observe
    except ImportError:  # keys set but the extra is not installed
        def passthrough_missing(func: F) -> F:
            return func

        return passthrough_missing

    def decorate(func: F) -> F:
        @observe(name=name, as_type="span")
        @wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate
