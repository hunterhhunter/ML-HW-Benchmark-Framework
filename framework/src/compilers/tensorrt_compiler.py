"""Build TensorRT plans from ONNX using one explicit batch profile."""

import hashlib
import os
import tempfile
import uuid
from pathlib import Path

from core.model_spec import Model_Spec
from .base import CompileResult, Compiler


def _source_path(model_spec: Model_Spec) -> Path:
    source = Path(model_spec.model_paths.get("onnx") or "").expanduser()
    if source.suffix.lower() != ".onnx" or not source.is_file():
        raise ValueError(f"TensorRT compilation requires an ONNX source file: {source}")
    return source


def _source_hash(source: Path) -> str:
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TensorRTCompiler(Compiler):
    """Build a new plan for the selected device on every compile call."""

    _ALLOWED = {"min_batch", "opt_batch", "max_batch", "workspace_bytes", "device_id"}

    def __init__(self, **compile_options):
        super().__init__(**compile_options)
        unknown = sorted(set(compile_options) - self._ALLOWED)
        if unknown:
            raise ValueError(f"Unsupported TensorRT compile option(s): {unknown}")
        for key, value in compile_options.items():
            if type(value) not in (str, int):
                raise ValueError(f"TensorRT {key} must be an integer")
        self.min_batch = int(compile_options.get("min_batch", 1))
        self.opt_batch = int(compile_options.get("opt_batch", 1))
        self.max_batch = int(compile_options.get("max_batch", 1))
        self.workspace_bytes = int(compile_options.get("workspace_bytes", 1 << 30))
        self.device_id = int(compile_options.get("device_id", 0))
        if not 1 <= self.min_batch <= self.opt_batch <= self.max_batch:
            raise ValueError("TensorRT batch profile must satisfy 1 <= min_batch <= opt_batch <= max_batch")
        if self.workspace_bytes < 1 or self.device_id < 0:
            raise ValueError("TensorRT workspace_bytes must be positive and device_id nonnegative")
        self._build_id = uuid.uuid4().hex[:12]

    def _plan_name(self, name: str, source_sha: str) -> str:
        return (
            f"{Path(name).name}_{source_sha[:12]}_"
            f"b{self.min_batch}-{self.opt_batch}-{self.max_batch}_{self._build_id}.plan"
        )

    def get_artifact_name(self, model_spec: Model_Spec) -> str:
        return self._plan_name(model_spec.name, _source_hash(_source_path(model_spec)))

    def _profile_shapes(self, tensor, model_spec: Model_Spec):
        if tensor.is_shape_tensor:
            raise NotImplementedError(f"TensorRT shape tensor input '{tensor.name}' is unsupported")
        shape = tuple(tensor.shape)
        if not shape:
            raise ValueError(f"TensorRT input '{tensor.name}' has no batch axis")
        bounds = (self.min_batch, self.opt_batch, self.max_batch)
        if shape[0] != -1 and any(bound != shape[0] for bound in bounds):
            raise ValueError(
                f"TensorRT input '{tensor.name}' has fixed batch={shape[0]}. "
                f"Set min_batch, opt_batch and max_batch to {shape[0]} or export a dynamic batch axis."
            )
        declared = model_spec.input_shapes.get(tensor.name)
        if declared is not None and len(declared) != len(shape):
            raise ValueError(f"TensorRT input '{tensor.name}' profile rank differs from ONNX")
        # Vary only the batch axis. Pin symbolic spatial/sequence dimensions.
        tail = []
        for axis, dim in enumerate(shape[1:], start=1):
            if dim == -1 and declared is not None:
                dim = declared[axis]
            if type(dim) is not int or dim < 1:
                raise ValueError(
                    f"TensorRT input '{tensor.name}' axis {axis} needs a positive model profile dimension"
                )
            tail.append(dim)
        if -1 in shape:
            return tuple((batch, *tail) for batch in bounds)
        return None

    def compile(self, model_spec: Model_Spec, output_dir: str) -> CompileResult:
        source = _source_path(model_spec)
        try:
            import tensorrt as trt
            from cuda.bindings import runtime as cudart
        except ImportError as exc:
            raise RuntimeError(
                "Native TensorRT compilation requires tensorrt and cuda-bindings"
            ) from exc
        if int(str(trt.__version__).split(".")[0]) < 10:
            raise RuntimeError("Native TensorRT compiler requires TensorRT 10 or newer")
        status = cudart.cudaSetDevice(self.device_id)
        status = status[0] if isinstance(status, tuple) else status
        if status != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaSetDevice failed with CUDA status {status}")

        source_sha = _source_hash(source)
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(source)):
            errors = [str(parser.get_error(index)) for index in range(parser.num_errors)]
            raise RuntimeError(f"TensorRT ONNX parse failed: {'; '.join(errors)}")
        if not network.num_inputs or not network.num_outputs:
            raise ValueError("TensorRT network must have both inputs and outputs")
        for index in range(network.num_outputs):
            output = network.get_output(index)
            if output.is_shape_tensor:
                raise NotImplementedError(f"TensorRT shape tensor output '{output.name}' is unsupported")

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, self.workspace_bytes)
        profile = None
        for index in range(network.num_inputs):
            tensor = network.get_input(index)
            shapes = self._profile_shapes(tensor, model_spec)
            if shapes is None:
                continue
            if profile is None:
                profile = builder.create_optimization_profile()
            if profile.set_shape(tensor.name, *shapes) is False:
                raise ValueError(f"TensorRT rejected shape profile for '{tensor.name}'")
        if profile is not None and config.add_optimization_profile(profile) == -1:
            raise ValueError("TensorRT rejected the optimization profile")

        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TensorRT engine build failed")
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        artifact = directory / self._plan_name(model_spec.name, source_sha)
        # Stage on the destination filesystem so a failed publish leaves no partial plan.
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            staged = Path(temporary) / "engine.plan"
            if not staged.write_bytes(serialized):
                raise RuntimeError("TensorRT engine build returned an empty plan")
            os.replace(staged, artifact)
        self._build_id = uuid.uuid4().hex[:12]
        return CompileResult(
            artifact_path=str(artifact),
            metadata={
                "compiler_name": "tensorrt",
                "compiler_version": str(trt.__version__),
                "artifact_format": "plan",
                "source_sha256": source_sha,
                "batch_profile": [self.min_batch, self.opt_batch, self.max_batch],
                "workspace_bytes": self.workspace_bytes,
                "device_id": self.device_id,
                "cache_hit": False,
            },
        )
