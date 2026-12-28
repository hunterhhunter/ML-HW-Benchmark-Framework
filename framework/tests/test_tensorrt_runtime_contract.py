"""TensorRT plan I/O contracts and resource ownership with a CPU-only fake SDK."""

from dataclasses import replace

import numpy as np
import pytest

from core.compiled_model import CompiledModel
from runtimes.tensorrt_rt import TensorRTRuntime
from test_tensorrt_native import _spec, fake_sdk  # noqa: F401


@pytest.fixture
def model(tmp_path):
    plan = tmp_path / "tiny.engine"
    plan.write_bytes(b"plan")
    return CompiledModel(_spec(tmp_path / "tiny.onnx"), "tensorrt", plan)


def _inputs(batch=2):
    return {"input": np.ones((batch, 2), dtype=np.float32)}


def test_optional_artifact_has_to_be_a_plan(model):
    runtime = TensorRTRuntime()
    assert runtime.is_compatible(model)
    assert not runtime.is_compatible(replace(model, artifact_path=None))
    assert not runtime.is_compatible(replace(model, backend_name="onnxruntime"))


def test_dynamic_tail_reuses_buffers_and_preserves_previous_result(fake_sdk, model):
    runtime = TensorRTRuntime()
    runtime.load(model)
    try:
        runtime.warmup(_inputs(1))
        full = runtime.run(_inputs(4))
        tail = runtime.run({"input": np.zeros((2, 2), dtype=np.float32)})
        np.testing.assert_array_equal(full["output"], np.full((4, 1), 2))
        np.testing.assert_array_equal(tail["output"], np.zeros((2, 1)))
        assert fake_sdk["mallocs"] == 4
        assert len(fake_sdk["freed"]) == 2
    finally:
        runtime.unload()
    assert len(fake_sdk["freed"]) == 4


def test_multiple_inputs_require_consistent_batches(fake_sdk, model, monkeypatch):
    engine = fake_sdk["engine_class"]
    monkeypatch.setattr(engine, "num_io_tensors", 3)
    monkeypatch.setattr(engine, "get_tensor_name", lambda self, i: ("input", "ids", "output")[i])
    monkeypatch.setattr(engine, "get_tensor_mode", lambda self, name: int(name == "output"))
    runtime = TensorRTRuntime()
    runtime.load(model)
    try:
        with pytest.raises(ValueError, match="inconsistent batch sizes"):
            runtime.run({**_inputs(2), "ids": np.ones((3, 2), dtype=np.float32)})
        assert fake_sdk["mallocs"] == 0
    finally:
        runtime.unload()


@pytest.mark.parametrize("fixed", [True, False])
def test_constrained_batch_is_not_available_for_queue_coalescing(
    fake_sdk, model, monkeypatch, fixed
):
    engine = fake_sdk["engine_class"]
    if fixed:
        monkeypatch.setattr(engine, "get_tensor_shape", lambda self, name: (2, 2))
        create = engine.create_execution_context

        def create_fixed(self):
            context = create(self)
            context.shape = (2, 2)
            return context

        monkeypatch.setattr(engine, "create_execution_context", create_fixed)
    else:
        monkeypatch.setattr(
            engine, "get_tensor_profile_shape",
            lambda self, name, profile: ((2, 2), (2, 2), (4, 2)),
        )
    runtime = TensorRTRuntime()
    runtime.load(model)
    try:
        assert runtime.max_concurrent_workers() == 1
        assert not runtime.supports_native_async()
        assert not runtime.supports_dynamic_batching()
        assert runtime.min_batch_size == 2
        assert runtime.max_batch_size == (2 if fixed else 4)
        with pytest.raises(ValueError, match="optimization profile"):
            runtime.run(_inputs(1))
        np.testing.assert_array_equal(runtime.run(_inputs())["output"], [[2], [2]])
    finally:
        runtime.unload()


def test_only_pinned_nonbatch_dimensions_are_supported(fake_sdk, model, monkeypatch):
    engine = fake_sdk["engine_class"]
    monkeypatch.setattr(engine, "get_tensor_shape", lambda self, name: (-1, -1))
    runtime = TensorRTRuntime()
    runtime.load(model)
    assert runtime.input_shapes["input"] == (-1, 2)
    monkeypatch.setattr(
        engine, "get_tensor_profile_shape",
        lambda self, name, profile: ((1, 2), (2, 2), (4, 3)),
    )
    with pytest.raises(NotImplementedError, match="non-batch"):
        runtime.load(model)
    assert runtime.engine is None
    assert fake_sdk["streams"] == ["create", "destroy"]


@pytest.mark.parametrize("method,value,message", [
    ("is_shape_inference_io", True, "shape tensor"),
    ("get_tensor_location", 1, "device memory"),
    ("get_tensor_format", 1, "non-linear"),
    ("get_tensor_vectorized_dim", 0, "non-linear"),
])
def test_reject_unsupported_io_before_stream_creation(
    fake_sdk, model, monkeypatch, method, value, message
):
    monkeypatch.setattr(fake_sdk["engine_class"], method, lambda self, name: value)
    runtime = TensorRTRuntime()
    with pytest.raises(NotImplementedError, match=message):
        runtime.load(model)
    assert runtime.engine is None
    assert fake_sdk["streams"] == []


def test_aliases_only_apply_to_plan_only_placeholders(fake_sdk, model, monkeypatch):
    engine = fake_sdk["engine_class"]
    monkeypatch.setattr(engine, "get_tensor_name", lambda self, i: ("images", "logits")[i])
    monkeypatch.setattr(engine, "get_tensor_mode", lambda self, name: int(name == "logits"))
    monkeypatch.setattr(engine, "get_tensor_shape", lambda self, name: (-1, 2))
    spec = replace(model.spec, model_paths={"plan": str(model.artifact_path)})
    runtime = TensorRTRuntime()
    runtime.load(replace(model, spec=spec))
    try:
        context = runtime.context
        bind = context.set_tensor_address
        names = {"images": "input", "logits": "output"}
        monkeypatch.setattr(context, "set_tensor_address", lambda name, ptr: bind(names[name], ptr))
        np.testing.assert_array_equal(runtime.run(_inputs())["output"], [[2], [2]])
        with pytest.raises(ValueError, match="expects inputs"):
            runtime.run({**_inputs(), "unknown": _inputs()["input"]})
        runtime.load(model)
        with pytest.raises(ValueError, match="images"):
            runtime.run(_inputs())
    finally:
        runtime.unload()


@pytest.mark.parametrize("shape", [(1, 1), (2, 1000), (2, 1, 1)])
def test_output_must_match_batch_and_decoder_shape(fake_sdk, model, monkeypatch, shape):
    runtime = TensorRTRuntime()
    runtime.load(model)
    try:
        monkeypatch.setattr(runtime.context, "get_tensor_shape", lambda name: shape)
        with pytest.raises(ValueError, match="does not match"):
            runtime.run(_inputs())
        assert fake_sdk["mallocs"] == 0
    finally:
        runtime.unload()


def test_unexpected_output_is_rejected_before_inference(fake_sdk, model, monkeypatch):
    engine = fake_sdk["engine_class"]
    monkeypatch.setattr(engine, "num_io_tensors", 3)
    monkeypatch.setattr(engine, "get_tensor_name", lambda self, i: ("input", "output", "extra")[i])
    runtime = TensorRTRuntime()
    runtime.load(model)
    try:
        with pytest.raises(ValueError, match="extra"):
            runtime.run(_inputs())
        assert fake_sdk["mallocs"] == 0
    finally:
        runtime.unload()


def test_reject_unresolved_output_before_allocating(fake_sdk, model, monkeypatch):
    runtime = TensorRTRuntime()
    runtime.load(model)
    try:
        monkeypatch.setattr(runtime.context, "get_tensor_shape", lambda name: (2, -1))
        with pytest.raises(ValueError, match="unresolved"):
            runtime.run(_inputs())
        assert fake_sdk["mallocs"] == 0
    finally:
        runtime.unload()


def test_failed_execution_drains_stream_and_releases_buffers(fake_sdk, model, monkeypatch):
    runtime = TensorRTRuntime()
    runtime.load(model)
    drained = []
    monkeypatch.setattr(runtime._cudart, "cudaStreamSynchronize", lambda s: drained.append(s) or 0)
    monkeypatch.setattr(runtime.context, "execute_async_v3", lambda stream: False)
    with pytest.raises(RuntimeError, match="execute_async_v3"):
        runtime.run(_inputs())
    runtime.unload()
    assert drained == [42]
    assert fake_sdk["streams"] == ["create", "destroy"]
    assert len(fake_sdk["freed"]) == fake_sdk["mallocs"] == 2


def test_unload_retries_only_failed_releases(fake_sdk, model, monkeypatch):
    runtime = TensorRTRuntime()
    runtime.load(model)
    runtime.run(_inputs())
    free = runtime._cudart.cudaFree
    failed = []

    def fail_once(ptr):
        if not failed:
            failed.append(ptr)
            return 1
        return free(ptr)

    monkeypatch.setattr(runtime._cudart, "cudaFree", fail_once)
    with pytest.raises(RuntimeError, match="cudaFree"):
        runtime.unload()
    assert fake_sdk["streams"] == ["create", "destroy"]
    assert len(fake_sdk["freed"]) == 1
    runtime.unload()
    assert len(fake_sdk["freed"]) == 2
    assert fake_sdk["freed"][-1] == failed[0]
