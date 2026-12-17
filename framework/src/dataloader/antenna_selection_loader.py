"""DataLoader for Massive MIMO antenna selection with optional FP32 reference CSVs."""

from pathlib import Path
from typing import Any, Dict

import numpy as np

from core.model_spec import Model_Spec
from .base import DataLoader


TOP8_CSV = "inference_top8_fp32.csv"
OUTPUTS_CSV = "inference_outputs_fp32.csv"


class AntennaSelectionLoader(DataLoader):
    def __init__(self, model_spec: Model_Spec, dataset_path: str, **kwargs):
        self.input_name = next(iter(model_spec.input_shapes))
        self.input_transform = kwargs.get("input_transform") # preprocess/hailo_mmimo_fc_hth로 바뀜 , init.py 참조  

        # Load binary test inputs: (N, 256) little-endian float64
        self.samples = np.memmap(dataset_path, dtype="<f8", mode="r").reshape(-1, 256)
        self.total_samples = len(self.samples)
        self.current_idx = 0

        self.ref_top_k: np.ndarray | None = None
        self.ref_logits: np.ndarray | None = None
        self._load_references(dataset_path, kwargs.get("label_path"))

    def _load_references(self, dataset_path: str, label_path: str | None) -> None:
        """Load FP32 top-8 and logit CSVs from label_path (or alongside dataset_path)."""
        if label_path:
            ref_dir = Path(label_path)
            if not ref_dir.exists():
                raise FileNotFoundError(f"Label path not found: {ref_dir}")
            # If a single CSV file was passed, search its parent directory for both CSVs
            if ref_dir.is_file():
                ref_dir = ref_dir.parent
        else:
            ref_dir = Path(dataset_path).parent

        top8_path = ref_dir / TOP8_CSV
        outputs_path = ref_dir / OUTPUTS_CSV

        if top8_path.is_file():
            self.ref_top_k = self._load_csv(top8_path, dtype=np.int64)
        if outputs_path.is_file():
            self.ref_logits = self._load_csv(outputs_path, dtype=np.float32)

    def _load_csv(self, path: Path, *, dtype) -> np.ndarray:
        """Load `sample_idx,...` CSV and align rows by sample_idx."""
        data = np.atleast_2d(np.loadtxt(path, delimiter=",", skiprows=1, dtype=dtype))
        indices = data[:, 0].astype(np.int64, copy=False)
        values = data[:, 1:]
        if not np.array_equal(indices, np.arange(len(indices), dtype=np.int64)):
            values = values[np.argsort(indices)]
        if len(values) < self.total_samples:
            raise ValueError(
                f"Reference CSV {path} has {len(values)} rows, fewer than {self.total_samples}."
            )
        return np.ascontiguousarray(values[: self.total_samples], dtype=dtype)

    def load_single(self):
        if self.current_idx >= self.total_samples:
            raise StopIteration
        sample = self.load_by_index(self.current_idx)
        self.current_idx += 1
        return sample

    def load_batch(self, batch_size):
        remaining = self.total_samples - self.current_idx
        return [self.load_single() for _ in range(min(batch_size, remaining))]

    def load_by_index(self, index):
        inputs = {self.input_name: self.preprocess(self.samples[index])}
        if self.input_transform is not None:
            inputs = self.input_transform(inputs)

        label: Dict[str, Any] | None = None
        if self.ref_top_k is not None or self.ref_logits is not None:
            label = {"sample_idx": int(index)}
            if self.ref_top_k is not None:
                label["top_k"] = self.ref_top_k[index]
            if self.ref_logits is not None:
                label["logits"] = self.ref_logits[index]

        return {"input": inputs, "label": label}

    def get_labels(self):
        if self.ref_top_k is None and self.ref_logits is None:
            return None
        labels: Dict[str, np.ndarray] = {}
        if self.ref_top_k is not None:
            labels["top_k"] = self.ref_top_k
        if self.ref_logits is not None:
            labels["logits"] = self.ref_logits
        return labels

    def get_metadata(self):
        return {
            "total_samples": self.total_samples,
            "has_reference_top_k": self.ref_top_k is not None,
            "has_reference_logits": self.ref_logits is not None,
        }

    def preprocess(self, raw_input):
        return raw_input.astype(np.float32)
