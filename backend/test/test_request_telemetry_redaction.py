"""OAuth codes and tokens in the query string must not reach logs or traces.

The OAuth callback carries ``code`` and ``state`` in its query string. The
DEBUG request log masks them, and FastAPI's built-in telemetry, which would
put the raw query on a span as ``url.query``, is turned off.
"""

import logging

import pytest
from fastapi import FastAPI
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from starlette.testclient import TestClient

from src.api.app import app


@pytest.fixture
def span_exporter(monkeypatch):
    """Make a configured SDK tracer provider the one FastAPI's telemetry sees."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr("opentelemetry.trace.get_tracer_provider", lambda: provider)
    return exporter


def test_plain_fastapi_app_would_export_the_query(span_exporter):
    """Control: without the opt-out, FastAPI puts the raw query on a span."""
    plain = FastAPI()

    @plain.get("/ping")
    def ping():
        return {}

    TestClient(plain).get("/ping?code=secret-code")
    queries = [span.attributes.get("url.query") for span in span_exporter.get_finished_spans()]
    assert any(q and "secret-code" in q for q in queries)


def test_codekb_app_exports_no_spans(span_exporter):
    TestClient(app).get("/api/health?code=secret-code&state=secret-state")
    assert span_exporter.get_finished_spans() == ()


def test_debug_request_log_masks_oauth_query_params(caplog):
    with caplog.at_level(logging.DEBUG, logger="codekb.api"):
        TestClient(app).get("/api/health?code=secret-code&state=secret-state&space=visible")
    logged = caplog.text
    assert "secret-code" not in logged
    assert "secret-state" not in logged
    assert "visible" in logged
