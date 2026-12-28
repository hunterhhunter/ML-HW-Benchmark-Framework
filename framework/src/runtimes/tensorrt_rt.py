"""Blocking TensorRT plan execution using the TensorRT 10 name-based API."""

import hashlib

import numpy as np

from core.compiled_model import CompiledModel
from .base import Runtime


def _input_profile(engine, name, shape):
    """Use profile 0 and permit variation only along the leading batch axis."""
    if not shape:
        raise ValueError(f"TensorRT input '{name}' has no batch axis")
    if -1 in shape:
        minimum, optimum, maximum = map(tuple, engine.get_tensor_profile_shape(name, 0))
        if minimum[1:] != maximum[1:] or optimum[1:] != minimum[1:]:
            raise NotImplementedError(
                f"TensorRT input '{name}' has dynamic non-batch dimensions"
            )
        if not 1 <= minimum[0] <= optimum[0] <= maximum[0]:
            raise ValueError(f"TensorRT input '{name}' has an invalid batch profile")
    else:
        minimum = maximum = shape
    if any(dim < 1 for dim in minimum):
        raise ValueError(f"TensorRT input '{name}' has an invalid shape {minimum}")
    return minimum, maximum


class TensorRTRuntime(Runtime):
    """Own one context and stream. Return NumPy outputs only after D2H completes."""

    def __init__(self, *, device="cuda", device_id=0):
        if device != "cuda":
            raise ValueError("TensorRT runtime requires device='cuda'")
        self.device = device
        if type(device_id) not in (str, int):
            raise ValueError("TensorRT device_id must be an integer")
        self.device_id = int(device_id)
        if self.device_id < 0:
            raise ValueError("device_id must be nonnegative")
        self._trt = None
        self._cudart = None
        self._stream = None
        self._buffers = {}
        self._clear_engine()

    def _clear_engine(self):
        self.context = None
        self.engine = None
        self._runtime = None
        self._logger = None
        self.compiled_model = None
        self.plan_sha256 = ""
        self.input_names = []
        self.output_names = []
        self.input_shapes = {}
        self._dtypes = {}
        self._dynamic_inputs = set()
        self._input_alias = self._output_alias = None
        self.min_batch_size = self.max_batch_size = 1

    def is_compatible(self, compiled_model: CompiledModel) -> bool:
        path = compiled_model.artifact_path
        return (
            compiled_model.backend_name == "tensorrt"
            and path is not None
            and path.suffix.lower() in {".plan", ".engine"}
        )

    def load(self, compiled_model: CompiledModel) -> None:
        if not self.is_compatible(compiled_model):
            raise ValueError(f"Incompatible TensorRT artifact: {compiled_model.artifact_path}")
        try:
            import tensorrt as trt
            from cuda.bindings import runtime as cudart
        except ImportError as exc:
            raise RuntimeError(
                "Native TensorRT requires the tensorrt and cuda-bindings Python packages"
            ) from exc
        if int(trt.__version__.split(".")[0]) < 10:
            raise RuntimeError("Native TensorRT runtime requires TensorRT 10 or newer")

        self.unload()
        self._trt = trt
        self._cudart = cudart
        self._cuda_call("cudaSetDevice", self.device_id)
        try:
            self._logger = trt.Logger(trt.Logger.WARNING)
            self._runtime = trt.Runtime(self._logger)
            plan = compiled_model.artifact_path.read_bytes()
            self.plan_sha256 = hashlib.sha256(plan).hexdigest()
            self.engine = self._runtime.deserialize_cuda_engine(plan)
            if self.engine is None:
                raise RuntimeError(
                    f"TensorRT engine deserialization failed: {compiled_model.artifact_path}"
                )
            self._inspect_io(compiled_model.spec)
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError("TensorRT execution context creation failed")
            self._stream = self._cuda_call("cudaStreamCreate")
            self.compiled_model = compiled_model
        except BaseException:
            self._clear_engine()
            raise

    def _inspect_io(self, spec):
        engine, trt = self.engine, self._trt
        bounds = []
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.is_shape_inference_io(name):
                raise NotImplementedError(f"TensorRT shape tensor '{name}' is unsupported")
            if engine.get_tensor_location(name) != trt.TensorLocation.DEVICE:
                raise NotImplementedError(f"TensorRT tensor '{name}' must use device memory")
            if (
                engine.get_tensor_format(name) != trt.TensorFormat.LINEAR
                or engine.get_tensor_vectorized_dim(name) != -1
            ):
                raise NotImplementedError(f"TensorRT tensor '{name}' uses non-linear I/O")
            self._dtypes[name] = np.dtype(trt.nptype(engine.get_tensor_dtype(name)))
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                self.output_names.append(name)
                continue
            self.input_names.append(name)
            shape = tuple(engine.get_tensor_shape(name))
            lo, hi = _input_profile(engine, name, shape)
            if -1 in shape:
                self._dynamic_inputs.add(name)
            self.input_shapes[name] = (shape[0], *lo[1:])
            bounds.append((lo[0], hi[0]))

        if not self.input_names or not self.output_names:
            raise RuntimeError("TensorRT engine must have input and output tensors")
        self.min_batch_size = max(lo for lo, _ in bounds)
        self.max_batch_size = min(hi for _, hi in bounds)
        if self.min_batch_size > self.max_batch_size:
            raise ValueError("TensorRT inputs have incompatible batch profiles")

        # Without ONNX the framework uses placeholders for auto-named tensors.
        # Only a single input or output can be mapped unambiguously.
        if "plan" in spec.model_paths and "onnx" not in spec.model_paths:
            if len(self.input_names) == 1 and set(spec.input_shapes) == {"input"}:
                self._input_alias = self.input_names[0]
            if len(self.output_names) == 1 and set(spec.output_shapes) == {"output"}:
                self._output_alias = self.output_names[0]

    def supports_dynamic_batching(self) -> bool:
        # The framework may flush a partial batch with a single sample.
        return self.min_batch_size == 1 and self.max_batch_size > 1

    def max_dynamic_batch_size(self) -> int:
        return self.max_batch_size if self.supports_dynamic_batching() else 1

    def _prepare_inputs(self, inputs):
        if self._input_alias and set(inputs) == {"input"}:
            inputs = {self._input_alias: inputs["input"]}
        if set(inputs) != set(self.input_names):
            raise ValueError(f"TensorRT expects inputs {self.input_names}, got {list(inputs)}")
        host = {}
        batches = set()
        for name, shape in self.input_shapes.items():
            array = np.asarray(inputs[name])
            if array.dtype != self._dtypes[name]:
                raise ValueError(
                    f"TensorRT input '{name}' requires dtype {self._dtypes[name]}, "
                    f"got {array.dtype}"
                )
            if array.ndim != len(shape) or array.shape[1:] != shape[1:]:
                raise ValueError(f"TensorRT input '{name}' expects {shape}, got {array.shape}")
            batches.add(array.shape[0])
            host[name] = np.ascontiguousarray(array)
        if len(batches) != 1:
            raise ValueError(f"TensorRT inputs have inconsistent batch sizes: {sorted(batches)}")
        batch = batches.pop()
        if not self.min_batch_size <= batch <= self.max_batch_size:
            raise ValueError(
                f"Batch {batch} outside TensorRT optimization profile "
                f"[{self.min_batch_size}, {self.max_batch_size}]"
            )
        for name in self._dynamic_inputs:
            if not self.context.set_input_shape(name, host[name].shape):
                raise ValueError(f"TensorRT rejected '{name}' shape {host[name].shape}")
        unresolved = self.context.infer_shapes()
        if unresolved:
            raise ValueError(f"TensorRT shapes remain unresolved: {list(unresolved)}")
        return host

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.context is None:
            raise RuntimeError("TensorRT engine is not loaded. Call load() first.")
        self._cuda_call("cudaSetDevice", self.device_id)
        host_inputs = self._prepare_inputs(inputs)
        batch = next(iter(host_inputs.values())).shape[0]
        expected = self.compiled_model.spec.output_shapes
        names = {"output"} if self._output_alias else set(self.output_names)
        if names != set(expected):
            raise ValueError(f"TensorRT outputs {self.output_names} do not match {list(expected)}")
        outputs = {}
        for name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            if not shape or any(dim <= 0 for dim in shape):
                raise ValueError(f"TensorRT output '{name}' has unresolved or empty shape {shape}")
            declared = expected["output" if self._output_alias else name]
            if shape[0] != batch or len(shape) != len(declared) or any(
                isinstance(dim, int) and dim > 0 and dim != actual
                for dim, actual in zip(declared[1:], shape[1:])
            ):
                raise ValueError(
                    f"TensorRT output '{name}' shape {shape} does not match "
                    f"profile {declared} with batch {batch}"
                )
            outputs[name] = np.empty(shape, dtype=self._dtypes[name])

        stream = self._stream
        kind = self._cudart.cudaMemcpyKind
        try:
            for name, array in {**host_inputs, **outputs}.items():
                ptr = self._buffer_for(name, array.nbytes)
                if not self.context.set_tensor_address(name, int(ptr)):
                    raise RuntimeError(f"TensorRT failed to bind tensor '{name}'")
            for name, array in host_inputs.items():
                self._cuda_call(
                    "cudaMemcpyAsync", self._buffers[name][0], array.ctypes.data,
                    array.nbytes, kind.cudaMemcpyHostToDevice, stream,
                )
            if not self.context.execute_async_v3(int(stream)):
                raise RuntimeError("TensorRT execute_async_v3 failed")
            for name, array in outputs.items():
                self._cuda_call(
                    "cudaMemcpyAsync", array.ctypes.data, self._buffers[name][0],
                    array.nbytes, kind.cudaMemcpyDeviceToHost, stream,
                )
            self._cuda_call("cudaStreamSynchronize", stream)
        except BaseException as error:
            # Drain pending copies before allowing the host arrays to go out of scope.
            try:
                self.unload()
            except Exception as cleanup_error:
                raise error from cleanup_error
            raise
        if self._output_alias:
            return {"output": outputs[self._output_alias]}
        return outputs

    def _buffer_for(self, name, size):
        previous = self._buffers.get(name)
        if previous is not None:
            if previous[1] >= size:
                return previous[0]
            self._cuda_call("cudaFree", previous[0])
            del self._buffers[name]
        ptr = self._cuda_call("cudaMalloc", size)
        self._buffers[name] = (ptr, size)
        return ptr

    def _cuda_call(self, name, *args):
        result = getattr(self._cudart, name)(*args)
        status = result[0] if isinstance(result, tuple) else result
        if status != self._cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"{name} failed with CUDA status {status}")
        return result[1] if isinstance(result, tuple) and len(result) > 1 else None

    def warmup(self, inputs: dict[str, np.ndarray], num_runs: int = 1) -> None:
        for _ in range(num_runs):
            self.run(inputs)

    def unload(self) -> None:
        if self._stream is None and not self._buffers:
            return
        self._cuda_call("cudaSetDevice", self.device_id)
        errors = []
        if self._stream is not None:
            try:
                self._cuda_call("cudaStreamSynchronize", self._stream)
            except Exception as exc:
                errors.append(exc)
        self._clear_engine()
        # A failed free should not prevent other releases. Retain failed handles for retry.
        for name, (ptr, _) in list(self._buffers.items()):
            try:
                self._cuda_call("cudaFree", ptr)
                del self._buffers[name]
            except Exception as exc:
                errors.append(exc)
        if self._stream is not None:
            try:
                self._cuda_call("cudaStreamDestroy", self._stream)
                self._stream = None
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]

    def get_device_spec(self) -> dict:
        return {
            "backend": "tensorrt",
            "device": self.device,
            "device_id": self.device_id,
            "plan_sha256": self.plan_sha256,
            "runtime_version": getattr(self._trt, "__version__", ""),
            "execution_binding": "tensorrt_native" if self.engine is not None else "",
        }
