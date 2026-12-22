"""Optional Arize Phoenix OpenTelemetry tracing setup (safe no-op when disabled)."""

import logging
from contextlib import nullcontext
from typing import Any

logger = logging.getLogger(__name__)

_TRACER: Any = None


def init_tracing(enabled: bool = False, project_name: str = "upsc-rag") -> bool:
    """Initialize local Arize Phoenix OpenTelemetry tracing if enabled and installed."""
    global _TRACER
    if not enabled:
        logger.debug("Phoenix tracing disabled; running in no-op mode.")
        return False

    try:
        from opentelemetry import trace
        from phoenix.otel import register

        tracer_provider = register(project_name=project_name, auto_instrument=False)
        _TRACER = trace.get_tracer(project_name, tracer_provider=tracer_provider)
        logger.info("Arize Phoenix OpenTelemetry tracing initialized for '%s'.", project_name)
        return True
    except ImportError:
        logger.warning(
            "ENABLE_PHOENIX_TRACING=true, but arize-phoenix / opentelemetry-sdk is not installed. "
            "Falling back to no-op tracing."
        )
        return False
    except Exception as exc:
        logger.warning("Failed to initialize Phoenix tracing (%s); continuing without tracing.", exc)
        return False


def start_span(name: str):
    """Return an OpenTelemetry span context manager, or a no-op nullcontext if tracing is off."""
    if _TRACER is None:
        return nullcontext()
    return _TRACER.start_as_current_span(name)
