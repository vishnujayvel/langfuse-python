import base64
import json
import threading
from queue import Queue
from types import SimpleNamespace
from typing import Iterable, Sequence
from unittest.mock import Mock

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from langfuse._client.client import Langfuse
from langfuse._client.span_processor import LangfuseSpanProcessor
from langfuse._task_manager.media_manager import MediaManager
from langfuse.types import MaskOtelSpansParams, MaskOtelSpansResult, OtelSpanPatch


class RaisingSpanExporter(SpanExporter):
    def __init__(self) -> None:
        self.export_calls = 0

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.export_calls += 1
        raise RuntimeError("synthetic secondary backend failure")

    def shutdown(self) -> None:
        pass


class BlockingSpanExporter(SpanExporter):
    def __init__(self) -> None:
        self.export_started = threading.Event()
        self.release = threading.Event()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.export_started.set()
        self.release.wait(timeout=10)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        self.release.set()


class RecordingExporter(InMemorySpanExporter):
    def __init__(self) -> None:
        super().__init__()
        self.export_batch_sizes: list[int] = []
        self.shutdown_calls = 0

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.export_batch_sizes.append(len(spans))
        return super().export(spans)

    def shutdown(self) -> None:
        self.shutdown_calls += 1
        super().shutdown()


@pytest.fixture
def make_provider() -> Iterable:
    providers: list[TracerProvider] = []

    def create(**processor_kwargs):
        provider = TracerProvider()
        processor = LangfuseSpanProcessor(
            public_key="pk-test",
            secret_key="sk-test",
            base_url="http://localhost:3000",
            **processor_kwargs,
        )
        provider.add_span_processor(processor)
        providers.append(provider)
        return provider, processor

    yield create

    for provider in providers:
        provider.shutdown()


def _names(exporter: InMemorySpanExporter) -> list[str]:
    return sorted(span.name for span in exporter.get_finished_spans())


def test_additional_exporters_receive_the_same_spans_as_langfuse(
    make_provider, memory_exporter
):
    first = InMemorySpanExporter()
    second = InMemorySpanExporter()
    provider, _ = make_provider(
        span_exporter=memory_exporter,
        should_export_span=lambda span: True,
        additional_span_exporters=[first, second],
    )
    tracer = provider.get_tracer("test-dual-write")

    with tracer.start_as_current_span("parent"):
        with tracer.start_as_current_span("child"):
            pass

    provider.force_flush()

    assert _names(memory_exporter) == ["child", "parent"]
    assert _names(first) == ["child", "parent"]
    assert _names(second) == ["child", "parent"]


def test_additional_exporters_apply_the_should_export_span_filter(
    make_provider, memory_exporter
):
    additional = InMemorySpanExporter()
    provider, _ = make_provider(
        span_exporter=memory_exporter,
        should_export_span=lambda span: span.name != "dropped",
        additional_span_exporters=[additional],
    )
    tracer = provider.get_tracer("test-dual-write")

    with tracer.start_as_current_span("kept"):
        pass
    with tracer.start_as_current_span("dropped"):
        pass

    provider.force_flush()

    assert _names(memory_exporter) == ["kept"]
    assert _names(additional) == ["kept"]


def test_additional_exporters_do_not_receive_other_projects_spans(
    make_provider, memory_exporter
):
    additional = InMemorySpanExporter()
    provider, _ = make_provider(
        span_exporter=memory_exporter,
        should_export_span=lambda span: True,
        additional_span_exporters=[additional],
    )
    other_project_tracer = provider.get_tracer(
        "langfuse-sdk", attributes={"public_key": "pk-other"}
    )

    with other_project_tracer.start_as_current_span("other-project"):
        pass

    provider.force_flush()

    assert len(memory_exporter.get_finished_spans()) == 0
    assert len(additional.get_finished_spans()) == 0


def test_additional_exporters_receive_masked_spans(make_provider, memory_exporter):
    additional = InMemorySpanExporter()

    def mask_otel_spans(*, params: MaskOtelSpansParams):
        return MaskOtelSpansResult(
            span_patches={
                identifier: OtelSpanPatch(set_attributes={"secret": "[masked]"})
                for identifier in params.spans
            }
        )

    provider, _ = make_provider(
        span_exporter=memory_exporter,
        should_export_span=lambda span: True,
        mask_otel_spans=mask_otel_spans,
        additional_span_exporters=[additional],
    )
    tracer = provider.get_tracer("test-dual-write")

    with tracer.start_as_current_span("with-secret") as span:
        span.set_attribute("secret", "hunter2")

    provider.force_flush()

    (langfuse_span,) = memory_exporter.get_finished_spans()
    (additional_span,) = additional.get_finished_spans()
    assert langfuse_span.attributes["secret"] == "[masked]"
    assert additional_span.attributes["secret"] == "[masked]"


def test_media_upload_stays_langfuse_only(make_provider, memory_exporter):
    additional = InMemorySpanExporter()
    media_manager = MediaManager(
        api_client=SimpleNamespace(media=Mock()),
        httpx_client=Mock(),
        media_upload_queue=Queue(),
    )
    provider, _ = make_provider(
        span_exporter=memory_exporter,
        should_export_span=lambda span: True,
        media_manager=media_manager,
        additional_span_exporters=[additional],
    )
    tracer = provider.get_tracer("test-dual-write")
    image_base64 = base64.b64encode(b"image-bytes").decode("utf-8")
    prompt = json.dumps(
        {"inline_data": {"mime_type": "image/jpeg", "data": image_base64}}
    )

    with tracer.start_as_current_span("media-span") as span:
        span.set_attribute("gen_ai.prompt", prompt)

    provider.force_flush()

    (langfuse_span,) = memory_exporter.get_finished_spans()
    (additional_span,) = additional.get_finished_spans()
    langfuse_payload = json.loads(langfuse_span.attributes["gen_ai.prompt"])
    assert langfuse_payload["inline_data"]["data"].startswith("@@@langfuseMedia:")
    assert additional_span.attributes["gen_ai.prompt"] == prompt


def test_failing_additional_exporter_does_not_affect_langfuse_export(
    make_provider, memory_exporter
):
    failing = RaisingSpanExporter()
    healthy = InMemorySpanExporter()
    provider, _ = make_provider(
        span_exporter=memory_exporter,
        should_export_span=lambda span: True,
        additional_span_exporters=[failing, healthy],
    )
    tracer = provider.get_tracer("test-dual-write")

    with tracer.start_as_current_span("survives"):
        pass

    provider.force_flush()

    assert failing.export_calls >= 1
    assert _names(memory_exporter) == ["survives"]
    assert _names(healthy) == ["survives"]


def test_flush_exports_langfuse_before_waiting_on_additional_exporters(
    make_provider, memory_exporter
):
    blocking = BlockingSpanExporter()
    provider, processor = make_provider(
        span_exporter=memory_exporter,
        should_export_span=lambda span: True,
        flush_interval=60,
        additional_span_exporters=[blocking],
    )
    tracer = provider.get_tracer("test-dual-write")

    try:
        with tracer.start_as_current_span("only"):
            pass

        assert _names(memory_exporter) == []

        flush_result: Queue = Queue()
        flush_thread = threading.Thread(
            target=lambda: flush_result.put(processor.force_flush()), daemon=True
        )
        flush_thread.start()

        assert blocking.export_started.wait(timeout=5)
        assert _names(memory_exporter) == ["only"]
        assert flush_thread.is_alive()

        blocking.release.set()
        flush_thread.join(timeout=5)

        assert not flush_thread.is_alive()
        assert flush_result.get_nowait() is True
    finally:
        blocking.release.set()


def test_failing_mask_drops_spans_for_additional_exporters(
    make_provider, memory_exporter
):
    additional = InMemorySpanExporter()

    def failing_mask(*, params: MaskOtelSpansParams) -> MaskOtelSpansResult:
        raise RuntimeError("synthetic mask failure")

    provider, _ = make_provider(
        span_exporter=memory_exporter,
        should_export_span=lambda span: True,
        mask_otel_spans=failing_mask,
        additional_span_exporters=[additional],
    )
    tracer = provider.get_tracer("test-dual-write")

    with tracer.start_as_current_span("secret") as span:
        span.set_attribute("user.email", "person@example.com")

    provider.force_flush()

    assert _names(memory_exporter) == []
    assert _names(additional) == []


def test_additional_exporters_use_flush_at_as_batch_size(make_provider):
    additional = RecordingExporter()
    provider, _ = make_provider(
        span_exporter=InMemorySpanExporter(),
        should_export_span=lambda span: True,
        flush_at=2,
        additional_span_exporters=[additional],
    )
    tracer = provider.get_tracer("test-dual-write")

    for name in ("a", "b", "c"):
        with tracer.start_as_current_span(name):
            pass

    provider.force_flush()

    assert _names(additional) == ["a", "b", "c"]
    assert max(additional.export_batch_sizes) <= 2


def test_force_flush_reports_failure_of_an_additional_processor(make_provider):
    _, processor = make_provider(
        span_exporter=InMemorySpanExporter(),
        additional_span_exporters=[InMemorySpanExporter()],
    )
    (additional_processor,) = processor._additional_span_processors
    additional_processor.force_flush = Mock(return_value=False)

    assert processor.force_flush() is False


def test_provider_shutdown_shuts_down_additional_exporters(make_provider):
    additional = RecordingExporter()
    provider, _ = make_provider(
        span_exporter=InMemorySpanExporter(),
        additional_span_exporters=[additional],
    )

    provider.shutdown()

    assert additional.shutdown_calls == 1


def test_processor_without_additional_exporters_exports_only_to_langfuse(
    make_provider, memory_exporter
):
    provider, processor = make_provider(
        span_exporter=memory_exporter,
        should_export_span=lambda span: True,
    )
    tracer = provider.get_tracer("test-dual-write")

    with tracer.start_as_current_span("only-langfuse"):
        pass

    provider.force_flush()

    assert len(processor._additional_span_processors) == 0
    assert _names(memory_exporter) == ["only-langfuse"]


def test_client_flush_exports_to_additional_exporters(memory_exporter):
    additional = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    langfuse = Langfuse(
        public_key="pk-dual-write",
        secret_key="sk-dual-write",
        base_url="http://localhost:3000",
        tracer_provider=tracer_provider,
        span_exporter=memory_exporter,
        additional_span_exporters=[additional],
    )

    try:
        with langfuse.start_as_current_observation(name="dual-write-span"):
            pass

        langfuse.flush()

        assert _names(memory_exporter) == ["dual-write-span"]
        assert _names(additional) == ["dual-write-span"]
    finally:
        tracer_provider.shutdown()
