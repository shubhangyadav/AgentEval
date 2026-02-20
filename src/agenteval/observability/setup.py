"""Phoenix + OpenInference setup for tracing Anthropic API calls.

Observability is opt-in. Call setup_phoenix_tracing() before creating
an AgentRunner to auto-trace all Anthropic calls to Phoenix.

Traces are grouped by test case: each test case gets a parent span
(with test_case_id, query, and complexity) and all Anthropic API calls
for that test case appear as child spans underneath it.
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Module-level tracer — set after setup_phoenix_tracing() is called
_tracer: Optional[object] = None


def setup_phoenix_tracing(
    project_name: str = "agenteval",
    endpoint: str = "http://127.0.0.1:6006/v1/traces",
) -> None:
    """Configure OpenInference tracing to send spans to a Phoenix instance.

    Must be called BEFORE creating any Anthropic client instances.

    Requires optional dependencies:
        pip install agenteval[observability]
    """
    global _tracer

    try:
        from openinference.instrumentation.anthropic import AnthropicInstrumentor
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk import trace as trace_sdk
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    except ImportError:
        raise ImportError(
            "Observability dependencies not installed. "
            "Run: pip install agenteval[observability]"
        )

    tracer_provider = trace_sdk.TracerProvider()
    tracer_provider.add_span_processor(
        SimpleSpanProcessor(OTLPSpanExporter(endpoint=endpoint))
    )
    AnthropicInstrumentor().instrument(tracer_provider=tracer_provider)

    # Create a tracer for manual parent spans
    _tracer = tracer_provider.get_tracer("agenteval")
    logger.info("Phoenix tracing configured → %s", endpoint)


def get_tracer() -> Optional[object]:
    """Return the configured OTel tracer, or None if tracing is not set up."""
    return _tracer


def launch_phoenix(port: int = 6006) -> None:
    """Launch a local Phoenix instance for trace visualization.

    Blocks until the user presses Ctrl+C.
    Requires: pip install agenteval[observability]
    """
    try:
        import phoenix as px
    except ImportError:
        raise ImportError(
            "Phoenix not installed. Run: pip install agenteval[observability]"
        )

    import signal
    import threading

    px.launch_app(port=port)
    logger.info("Phoenix running at http://127.0.0.1:%d", port)

    # Block until Ctrl+C — px.launch_app() runs in a background thread
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        stop.wait()
    except KeyboardInterrupt:
        pass
