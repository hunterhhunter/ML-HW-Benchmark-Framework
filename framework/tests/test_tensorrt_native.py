"""Native TensorRT compiler/runtime contracts without requiring a GPU SDK."""

import ctypes
import hashlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import main as cli

from compilers import get_compiler
from core.async_inference.types import AsyncInferenceConfig, RunStatus
from core.benchmarkrunner import BenchmarkRunner
from core.compiled_model import CompiledModel
from core.inference_engine import InferenceEngine
from core.model_spec import Model_Spec, Task
from core.targets import get_target, resolve_target, validate_registry_graph
from main import _safe_runtime_diagnostics, build_parser
from runtimes import create_runtime


def _spec(path):
    return Model_Spec(
        name="tiny",
        task=Task.IMAGE_CLASSIFICATION,
        input_shapes={"input": (1, 2)},
        input_dtype={"input": "float32"},
        output_shapes={"output": (1, 1)},
        model_paths={"onnx": str(path)},
    )


@pytest.fixture
def fake_sdk(monkeypatch):
    state = {
        "profile": None, "device": None, "freed": [], "streams": [],
        "mallocs": 0,
        "network_shape": (-1, 2),
    }
    buffers = {}

    class TensorIOMode:
        INPUT = 0
        OUTPUT = 1

    class TensorFormat:
        LINEAR = 0

    class Logger:
        WARNING = 1

        def __init__(self, level):
            self.level = level

    class Engine:
        num_io_tensors = 2

        def get_tensor_name(self, index):
            return ("input", "output")[index]

        def get_tensor_mode(self, name):
            return TensorIOMode.INPUT if name == "input" else TensorIOMode.OUTPUT

        def get_tensor_dtype(self, name):
            return "float32"

        def get_tensor_shape(self, name):
            return (-1, 2) if name == "input" else (-1, 1)

        def get_tensor_profile_shape(self, name, index):
            return ((1, 2), (2, 2), (4, 2))

        def get_tensor_location(self, name):
            return trt.TensorLocation.DEVICE

        def is_shape_inference_io(self, name):
            return False

        def get_tensor_vectorized_dim(self, name):
            return -1

        def get_tensor_format(self, name):
            return TensorFormat.LINEAR

        def create_execution_context(self):
            return Context()

    class Context:
        def __init__(self):
            self.shape = None
            self.addresses = {}

        def set_input_shape(self, name, shape):
            self.shape = shape
            return 1 <= shape[0] <= 4

        def infer_shapes(self):
            return []

        def get_tensor_shape(self, name):
            return (self.shape[0], 1)

        def set_tensor_address(self, name, ptr):
            self.addresses[name] = ptr
            return True

        def execute_async_v3(self, stream):
            count = self.shape[0]
            source = np.ctypeslib.as_array(
                (ctypes.c_float * (count * 2)).from_address(self.addresses["input"])
            ).reshape(count, 2)
            dest = np.ctypeslib.as_array(
                (ctypes.c_float * count).from_address(self.addresses["output"])
            )
            dest[:] = source.sum(axis=1)
            return True

    class Runtime:
        def __init__(self, logger):
            pass

        def deserialize_cuda_engine(self, data):
            return Engine() if data == b"plan" else None

    class Profile:
        def set_shape(self, name, smallest, optimum, largest):
            state["profile"] = (name, smallest, optimum, largest)
            return None

    class Network:
        num_inputs = 1
        num_outputs = 1

        def get_output(self, index):
            return types.SimpleNamespace(name="output", is_shape_tensor=False)

        def get_input(self, index):
            return types.SimpleNamespace(name="input", shape=state["network_shape"], is_shape_tensor=False)

    class Parser:
        num_errors = 0

        def __init__(self, network, logger):
            pass

        def parse_from_file(self, path):
            return Path(path).exists()

    class Config:
        def set_memory_pool_limit(self, kind, size):
            pass

        def add_optimization_profile(self, profile):
            pass

    class Builder:
        def __init__(self, logger):
            pass

        def create_network(self, flags):
            return Network()

        def create_builder_config(self):
            return Config()

        def create_optimization_profile(self):
            return Profile()

        def build_serialized_network(self, network, config):
            return b"plan"

    trt = types.ModuleType("tensorrt")
    trt.__version__ = "10.13.0"
    trt.Logger = Logger
    trt.Runtime = Runtime
    trt.TensorIOMode = TensorIOMode
    trt.TensorFormat = TensorFormat
    trt.TensorLocation = types.SimpleNamespace(DEVICE=0, HOST=1)
    state["engine_class"] = Engine
    trt.nptype = lambda dtype: np.float32
    trt.Builder = Builder
    trt.OnnxParser = Parser
    trt.MemoryPoolType = types.SimpleNamespace(WORKSPACE=0)
    monkeypatch.setitem(sys.modules, "tensorrt", trt)

    cudart = types.ModuleType("cuda.bindings.runtime")
    cudart.cudaError_t = types.SimpleNamespace(cudaSuccess=0)
    cudart.cudaMemcpyKind = types.SimpleNamespace(
        cudaMemcpyHostToDevice=1, cudaMemcpyDeviceToHost=2
    )

    def set_device(device):
        state["device"] = device
        return 0

    def allocate(size):
        state["mallocs"] += 1
        buffer = ctypes.create_string_buffer(size)
        ptr = ctypes.addressof(buffer)
        buffers[ptr] = buffer
        return (0, ptr)

    def copy(dest, source, size, kind, stream):
        ctypes.memmove(dest, source, size)
        return 0

    def free(ptr):
        state["freed"].append(ptr)
        buffers.pop(ptr)
        return 0

    def stream_create():
        state["streams"].append("create")
        return (0, 42)

    def stream_destroy(stream):
        state["streams"].append("destroy")
        return 0

    cudart.cudaSetDevice = set_device
    cudart.cudaMalloc = allocate
    cudart.cudaMemcpyAsync = copy
    cudart.cudaFree = free
    cudart.cudaStreamCreate = stream_create
    cudart.cudaStreamSynchronize = lambda stream: 0
    cudart.cudaStreamDestroy = stream_destroy
    cuda = types.ModuleType("cuda")
    cuda.bindings = types.ModuleType("cuda.bindings")
    cuda.bindings.runtime = cudart
    monkeypatch.setitem(sys.modules, "cuda", cuda)
    monkeypatch.setitem(sys.modules, "cuda.bindings", cuda.bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.runtime", cudart)
    return state


def test_native_tensorrt_target_and_cli_are_registered():
    target = get_target("tensorrt")
    assert target.runtime_name == target.compiler_name == "tensorrt"
    assert target.artifact_format == "plan"
    assert resolve_target(None, "tensorrt", "cuda") == target
    assert build_parser().parse_args(["--model", "resnet50", "--target", "tensorrt"]).target == "tensorrt"
    assert validate_registry_graph([target])["ok"]
    assert get_target("cuda").runtime_name == "onnxruntime"


@pytest.mark.parametrize("build", [True, False])
def test_cli_build_or_reuse_uses_the_actual_plan(fake_sdk, tmp_path, monkeypatch, build):
    engine = tmp_path / "tiny.engine"
    engine.write_bytes(b"plan")
    source = tmp_path / "tiny.onnx"
    source.write_bytes(b"onnx")
    options = (
        ["--onnx", str(source), "--compile-option", "max_batch=4"]
        if build else ["--no-compile", "--artifact", str(engine)]
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "main.py", "--target", "tensorrt", "--model", "resnet50", "--dataset", str(tmp_path),
        "--runtime-option", "device_id=2", "--batch-size", "2", "--inference-mode", "async_queue",
        *options,
    ])
    monkeypatch.setattr(cli, "run_auto_prepare", lambda *args: None)
    if build:
        monkeypatch.setattr(cli, "create_model_spec", lambda *args, **kwargs: _spec(source))

    def make_loader(**kwargs):
        assert not kwargs.get("cache_dir")
        return types.SimpleNamespace(total_samples=4, get_metadata=lambda: {"total_samples": 4})

    def check(args, runtime, target, **kwargs):
        try:
            plan = runtime.compiled_model.artifact_path.resolve()
            if build:
                assert plan.suffix == ".plan"
                assert fake_sdk["profile"] == ("input", (1, 2), (2, 2), (4, 2))
            else:
                assert plan == engine and args.onnx is None
                assert runtime.compiled_model.spec.model_paths == {"plan": str(plan)}
            assert target.monitor_options["nvidia"] == {"cuda_device_id": 2}
            assert fake_sdk["device"] == 2
            diagnostics = _safe_runtime_diagnostics(runtime)
            assert diagnostics["plan_sha256"] == hashlib.sha256(plan.read_bytes()).hexdigest()
            metadata = cli._async_run_metadata(args, "IMAGE_CLASSIFICATION", {}, diagnostics)
            assert metadata["model_artifact_path"] == str(plan)
            return 0
        finally:
            runtime.unload()

    monkeypatch.setattr(cli, "create_dataloader", make_loader)
    monkeypatch.setattr(cli, "execute_benchmark", check)
    assert cli.main() == 0
    assert get_target("tensorrt").monitor_options == {}


@pytest.mark.parametrize("invalid", [True, None, 0.5, -1])
def test_reject_invalid_device_id(invalid):
    args = build_parser().parse_args(["--model", "resnet50", "--target", "tensorrt"])
    with pytest.raises(ValueError, match="device_id"):
        cli._configure_tensorrt(args, {}, {"device_id": invalid})


def test_reject_conflicting_cli_options():
    args = build_parser().parse_args(["--model", "resnet50", "--target", "tensorrt"])
    with pytest.raises(ValueError, match="same nonnegative device_id"):
        cli._configure_tensorrt(args, {"device_id": "1"}, {"device_id": 0})
    with pytest.raises(ValueError, match="Unsupported"):
        cli._configure_tensorrt(args, {}, {"invalid": True})
    args.artifact = "model.plan"
    with pytest.raises(ValueError, match="--no-compile"):
        cli._configure_tensorrt(args, {}, {})
    args.compile = False
    with pytest.raises(ValueError, match="--compile-option"):
        cli._configure_tensorrt(args, {"max_batch": 4}, {})
    args.worker_count = 2
    with pytest.raises(ValueError, match="--worker-count"):
        cli._configure_tensorrt(args, {}, {})


def test_sync_tail_is_checked_only_when_run_and_async_needs_batch_one():
    runtime = types.SimpleNamespace(min_batch_size=16, max_batch_size=16)
    loader = types.SimpleNamespace(get_metadata=lambda: {"total_samples": 5000})
    args = types.SimpleNamespace(batch_size=16, max_steps=312, inference_mode="sync")
    cli._validate_tensorrt_batches(args, runtime, loader)
    args.max_steps = 313
    with pytest.raises(ValueError, match="final batch of 8"):
        cli._validate_tensorrt_batches(args, runtime, loader)
    runtime.min_batch_size = 8
    cli._validate_tensorrt_batches(args, runtime, loader)
    args.inference_mode = "async_queue"
    with pytest.raises(ValueError, match="minimum batch of 1"):
        cli._validate_tensorrt_batches(args, runtime, loader)


def test_monitor_matches_cuda_device_by_pci_bus(fake_sdk, monkeypatch):
    from monitors import nvidia_collector

    cuda = sys.modules["cuda.bindings.runtime"]
    cuda.cudaDeviceGetPCIBusId = lambda length, device: (0, f"0000:0{device}:00.0".encode())
    nvml = types.SimpleNamespace(
        nvmlInit=lambda: None, nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByPciBusId=lambda bus: bus,
        nvmlDeviceGetName=lambda handle: "GPU",
        nvmlDeviceGetMemoryInfo=lambda handle: types.SimpleNamespace(used=0, total=1),
    )
    monkeypatch.setattr(nvidia_collector, "pynvml", nvml, raising=False)
    collector = nvidia_collector.NvidiaCollector(cuda_device_id=2)
    collector.init_nvml()
    assert collector._handle == b"0000:02:00.0"
    collector.stop()


def test_native_tensorrt_compiler_builds_explicit_batch_profile(fake_sdk, tmp_path):
    source = tmp_path / "tiny.onnx"
    source.write_bytes(b"onnx")
    compiler = get_compiler("tensorrt", min_batch=1, opt_batch=2, max_batch=4)
    result = compiler.compile(_spec(source), str(tmp_path / "output"))
    assert Path(result.artifact_path).read_bytes() == b"plan"
    assert result.metadata["batch_profile"] == [1, 2, 4]
    assert result.metadata["cache_hit"] is False
    assert fake_sdk["profile"] == ("input", (1, 2), (2, 2), (4, 2))


def test_native_tensorrt_runtime_executes_dynamic_batch(fake_sdk, tmp_path):
    source = tmp_path / "tiny.onnx"
    source.write_bytes(b"onnx")
    plan = tmp_path / "tiny.plan"
    plan.write_bytes(b"plan")
    runtime = create_runtime("tensorrt", device="cuda")
    runtime.load(CompiledModel(_spec(source), "tensorrt", plan))
    try:
        assert runtime.max_dynamic_batch_size() == 4
        assert runtime.supports_dynamic_batching()
        outputs = runtime.run({"input": np.array([[1, 2], [3, 4]], dtype=np.float32)})
        np.testing.assert_array_equal(outputs["output"], [[3], [7]])
        second = runtime.run({"input": np.array([[5, 6], [7, 8]], dtype=np.float32)})
        np.testing.assert_array_equal(second["output"], [[11], [15]])
        assert runtime.get_device_spec()["execution_binding"] == "tensorrt_native"
        assert _safe_runtime_diagnostics(runtime)["execution_binding"] == "tensorrt_native"
        assert _safe_runtime_diagnostics(runtime)["backend"] == "tensorrt"
        assert fake_sdk["device"] == 0
        assert fake_sdk["mallocs"] == 2
        assert fake_sdk["streams"] == ["create"]
        with pytest.raises(ValueError, match="expects"):
            runtime.run({"input": np.zeros((2, 3), dtype=np.float32)})
        with pytest.raises(ValueError, match="requires dtype"):
            runtime.run({"input": np.zeros((2, 2), dtype=np.float16)})
        with pytest.raises(ValueError, match="optimization profile"):
            runtime.run({"input": np.zeros((5, 2), dtype=np.float32)})
    finally:
        runtime.unload()
    assert len(fake_sdk["freed"]) == 2
    assert fake_sdk["streams"] == ["create", "destroy"]


def test_native_tensorrt_runtime_rejects_bad_plan(fake_sdk, tmp_path):
    source = tmp_path / "tiny.onnx"
    source.write_bytes(b"onnx")
    plan = tmp_path / "bad.plan"
    plan.write_bytes(b"bad")
    runtime = create_runtime("tensorrt", device="cuda")
    with pytest.raises(RuntimeError, match="deserialization failed"):
        runtime.load(CompiledModel(_spec(source), "tensorrt", plan))
    assert runtime.engine is None


def test_native_tensorrt_compiler_rejects_fixed_batch_for_larger_request(fake_sdk, tmp_path):
    fake_sdk["network_shape"] = (1, 2)
    source = tmp_path / "tiny.onnx"
    source.write_bytes(b"onnx")
    compiler = get_compiler("tensorrt", min_batch=1, opt_batch=4, max_batch=4)
    with pytest.raises(ValueError, match="fixed batch=1"):
        compiler.compile(_spec(source), str(tmp_path / "output"))


def test_native_tensorrt_compiler_pins_other_dynamic_axes_from_profile(fake_sdk, tmp_path):
    fake_sdk["network_shape"] = (-1, -1)
    source = tmp_path / "tiny.onnx"
    source.write_bytes(b"onnx")
    compiler = get_compiler("tensorrt", min_batch=1, opt_batch=2, max_batch=4)
    compiler.compile(_spec(source), str(tmp_path / "output"))
    assert fake_sdk["profile"] == ("input", (1, 2), (2, 2), (4, 2))


def test_native_tensorrt_runner_passes_batched_inputs(fake_sdk, tmp_path):
    from test_async_onnx_cpu import SumEvaluator, TinySumLoader

    source = tmp_path / "tiny.onnx"
    source.write_bytes(b"onnx")
    plan = tmp_path / "tiny.plan"
    plan.write_bytes(b"plan")
    runtime = create_runtime("tensorrt", device="cuda")
    runtime.load(CompiledModel(_spec(source), "tensorrt", plan))
    try:
        result = BenchmarkRunner(
            TinySumLoader(), runtime, SumEvaluator()
        ).run(warmup_runs=0, batch_size=2)
        assert result == {"accuracy": 1.0, "Total Samples": 4}
    finally:
        runtime.unload()


def test_native_tensorrt_async_queue_batches_requests(fake_sdk, tmp_path):
    from test_async_onnx_cpu import SumEvaluator, TinySumLoader

    source = tmp_path / "tiny.onnx"
    source.write_bytes(b"onnx")
    plan = tmp_path / "tiny.plan"
    plan.write_bytes(b"plan")
    runtime = create_runtime("tensorrt", device="cuda")
    runtime.load(CompiledModel(_spec(source), "tensorrt", plan))
    try:
        result = InferenceEngine(
            TinySumLoader(), runtime, SumEvaluator()
        ).run_async(
            AsyncInferenceConfig(
                queue_capacity=4,
                max_batch_size=2,
                batch_timeout_ms=10,
                min_samples=1,
            ),
            warmup_runs=0,
        )
        assert result.status is RunStatus.VALID
        assert result.metrics["Total Samples"] == 4
        assert result.details["batch_size"]["max"] == 2.0
    finally:
        runtime.unload()
