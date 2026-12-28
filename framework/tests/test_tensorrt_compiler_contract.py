"""TensorRT compiler checks that do not require a GPU or installed SDK."""

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from compilers import get_compiler
from test_tensorrt_native import _spec, fake_sdk


@pytest.fixture
def model(tmp_path):
    source = tmp_path / "tiny.onnx"
    source.write_bytes(b"onnx")
    return _spec(source)


@pytest.mark.parametrize("options", [
    {"max_batch": 0}, {"opt_batch": 5, "max_batch": 4}, {"min_batch": 2},
    {"device_id": -1}, {"workspace_bytes": 0}, {"min_batch": 1.1}, {"unknown": 1},
])
def test_invalid_options_fail_before_sdk_import(options):
    with pytest.raises(ValueError):
        get_compiler("tensorrt", **options)


def test_sdk_is_only_required_at_build_time(monkeypatch, model, tmp_path):
    monkeypatch.setitem(sys.modules, "tensorrt", None)
    compiler = get_compiler("tensorrt")
    with pytest.raises(RuntimeError, match="requires tensorrt"):
        compiler.compile(model, tmp_path)


def test_repeated_fixed_batch_builds_publish_distinct_plans(fake_sdk, model, tmp_path):
    fake_sdk["network_shape"] = (4, 2)
    compiler = get_compiler(
        "tensorrt", min_batch="4", opt_batch="4", max_batch="4", device_id="1",
    )
    predicted = compiler.get_artifact_name(model)
    first = compiler.compile(model, tmp_path)
    second = compiler.compile(model, tmp_path)
    assert Path(first.artifact_path).name == predicted
    assert first.artifact_path != second.artifact_path
    assert Path(first.artifact_path).read_bytes() == Path(second.artifact_path).read_bytes() == b"plan"
    assert first.metadata["source_sha256"] == hashlib.sha256(b"onnx").hexdigest()
    assert first.metadata["batch_profile"] == [4, 4, 4]
    assert fake_sdk["device"] == 1
    assert fake_sdk["profile"] is None


def test_symbolic_non_batch_axes_need_a_declared_size(fake_sdk, model, tmp_path):
    fake_sdk["network_shape"] = (-1, -1)
    model.input_shapes["input"] = (1, -1)
    with pytest.raises(ValueError, match="axis 1"):
        get_compiler("tensorrt").compile(model, tmp_path)


@pytest.mark.parametrize("direction", ["input", "output"])
def test_shape_tensor_io_is_rejected(fake_sdk, monkeypatch, model, tmp_path, direction):
    import tensorrt as trt

    network = trt.Builder(None).create_network(0)
    tensor = SimpleNamespace(name="shape", is_shape_tensor=True)
    monkeypatch.setattr(network, f"get_{direction}", lambda i: tensor)
    monkeypatch.setattr(trt.Builder, "create_network", lambda self, flags: network)
    with pytest.raises(NotImplementedError, match=f"shape tensor {direction}"):
        get_compiler("tensorrt").compile(model, tmp_path)


def test_parser_error_includes_sdk_diagnostics(fake_sdk, monkeypatch, model, tmp_path):
    import tensorrt as trt

    monkeypatch.setattr(trt.OnnxParser, "parse_from_file", lambda self, path: False)
    monkeypatch.setattr(trt.OnnxParser, "num_errors", 1)
    monkeypatch.setattr(trt.OnnxParser, "get_error", lambda self, i: "unsupported op", raising=False)
    with pytest.raises(RuntimeError, match="unsupported op"):
        get_compiler("tensorrt").compile(model, tmp_path)


def test_rejected_profile_stops_the_build(fake_sdk, monkeypatch, model, tmp_path):
    import tensorrt as trt

    config = trt.Builder(None).create_builder_config()
    monkeypatch.setattr(config, "add_optimization_profile", lambda profile: -1)
    monkeypatch.setattr(trt.Builder, "create_builder_config", lambda self: config)
    with pytest.raises(ValueError, match="optimization profile"):
        get_compiler("tensorrt").compile(model, tmp_path)


@pytest.mark.parametrize("plan", [None, b""])
def test_invalid_build_never_publishes_a_plan(fake_sdk, monkeypatch, model, tmp_path, plan):
    import tensorrt as trt

    monkeypatch.setattr(trt.Builder, "build_serialized_network", lambda *args: plan)
    with pytest.raises(RuntimeError, match="TensorRT engine build"):
        get_compiler("tensorrt").compile(model, tmp_path)
    assert not list(tmp_path.rglob("*.plan"))


def test_failed_publish_preserves_previous_plan(fake_sdk, monkeypatch, model, tmp_path):
    def fail_replace(source, target):
        raise OSError("publish failed")

    compiler = get_compiler("tensorrt")
    output = tmp_path / "plans"
    first = compiler.compile(model, output)
    monkeypatch.setattr("compilers.tensorrt_compiler.os.replace", fail_replace)
    with pytest.raises(OSError, match="publish failed"):
        compiler.compile(model, output)
    assert list(output.iterdir()) == [Path(first.artifact_path)]
