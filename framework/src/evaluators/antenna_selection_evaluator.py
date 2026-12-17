"""Streaming evaluator for Massive MIMO antenna selection."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from core.inference_result import InferenceResult
from core.model_spec import Model_Spec, Task
from decoders.antenna_selection import LOGITS_KEY, TOP_K_KEY
from .base import Evaluator


class AntennaSelectionEvaluator(Evaluator):
    """Streaming evaluator comparing NPU predictions against FP32 references."""

    def __init__(self, **eval_options):
        # Use select_k to avoid colliding with main.py's default top_k=(1, 5) for image classification.
        self.select_k = int(eval_options.get("select_k", 8))
        self._reset()

    def _reset(self) -> None:
        self._total_samples = 0
        self._timings: List[float] = []

        # Running accumulators for Top-K selection metrics
        self._topk_n = 0
        self._set_exact = 0
        self._ordered_exact = 0
        self._top1_exact = 0
        self._overlap_sum = 0.0

        # Running accumulators for FP32 logit error metrics
        self._logit_n = 0
        self._logit_elems = 0
        self._abs_err_sum = 0.0
        self._sq_err_sum = 0.0
        self._cosine_sum = 0.0

    def add_batch(
        self, outputs: Dict[str, np.ndarray], labels: Any, timing_ms: float
    ) -> None:
        """Process one decoded batch and accumulate lightweight statistics."""
        logits = (
            np.asarray(outputs[LOGITS_KEY], dtype=np.float32)
            if LOGITS_KEY in outputs
            else None
        )
        if TOP_K_KEY in outputs:
            pred_top_k = np.asarray(outputs[TOP_K_KEY], dtype=np.int64)[:, : self.select_k]
        else:
            # Fallback when invoked directly without a decoder
            raw = (
                logits
                if logits is not None
                else np.asarray(next(iter(outputs.values())), dtype=np.float32)
            )
            logits = raw.reshape(raw.shape[0], -1) if raw.ndim > 1 else raw.reshape(1, -1)
            pred_top_k = np.argsort(-logits, axis=1, kind="stable")[:, : self.select_k]

        self._total_samples += int(pred_top_k.shape[0])
        self._timings.append(
            float(timing_ms["total_ms"]) if isinstance(timing_ms, dict) else float(timing_ms)
        )

        ref_top_k, ref_logits = self._parse_labels(labels)
        if ref_top_k is not None:
            self._update_top_k(pred_top_k, ref_top_k)
        if ref_logits is not None and logits is not None:
            self._update_logits(logits, ref_logits)

    def compute(self) -> Dict[str, Any]:
        """Compute final benchmark metrics from accumulated streaming stats."""
        if self._total_samples == 0:
            return {"Total Samples": 0}

        k = self.select_k
        metrics: Dict[str, Any] = {"Total Samples": self._total_samples}

        if self._topk_n > 0:
            metrics[f"Top-{k} Set Exact Match (%)"] = (self._set_exact / self._topk_n) * 100.0
            metrics[f"Top-{k} Overlap (%)"] = (self._overlap_sum / self._topk_n) * 100.0
            metrics[f"Top-{k} Ordered Match (%)"] = (self._ordered_exact / self._topk_n) * 100.0
            metrics["Top-1 Match (%)"] = (self._top1_exact / self._topk_n) * 100.0

        if self._logit_n > 0:
            metrics["Logit MAE"] = self._abs_err_sum / self._logit_elems
            metrics["Logit RMSE"] = float(np.sqrt(self._sq_err_sum / self._logit_elems))
            metrics["Logit Cosine Similarity"] = self._cosine_sum / self._logit_n

        if self._timings:
            total_sec = float(np.sum(self._timings)) / 1000.0
            metrics["Average Latency (ms)"] = float(np.mean(self._timings))
            metrics["P99 Latency (ms)"] = float(np.percentile(self._timings, 99))
            metrics["Samples/s"] = self._total_samples / total_sec if total_sec > 0 else 0.0

        return metrics

    def evaluate(self, result: InferenceResult) -> Dict[str, Any]:
        """Batch-compatible evaluation entry point (primarily for unit tests)."""
        self._reset()
        timing = float(np.mean(result.timing_records)) if result.timing_records else 0.0
        self.add_batch(result.outputs, result.labels, timing)
        self._timings = [float(t) for t in result.timing_records]
        return self.compute()

    def is_applicable(self, device_spec: Dict[str, Any], model_spec: Model_Spec) -> bool:
        return getattr(model_spec, "task", None) == Task.ANTENNA_SELECTION

    def get_metric_names(self) -> List[str]:
        k = self.select_k
        return [
            "Total Samples",
            f"Top-{k} Set Exact Match (%)",
            f"Top-{k} Overlap (%)",
            f"Top-{k} Ordered Match (%)",
            "Top-1 Match (%)",
            "Logit MAE",
            "Logit RMSE",
            "Logit Cosine Similarity",
            "Average Latency (ms)",
            "P99 Latency (ms)",
            "Samples/s",
        ]

    # --- Internal helpers ---

    def _parse_labels(self, labels: Any):
        if labels is None:
            return None, None
        if isinstance(labels, dict):
            top_k = labels.get("top_k")
            logits = labels.get("logits")
            return (
                np.asarray(top_k, dtype=np.int64) if top_k is not None else None,
                np.asarray(logits, dtype=np.float32) if logits is not None else None,
            )
        # DataLoader -> collate_batch() passes a list of per-sample label dicts.
        if isinstance(labels, list) and labels and isinstance(labels[0], dict):
            ref_top_k = (
                np.stack([x["top_k"] for x in labels], axis=0).astype(np.int64)
                if "top_k" in labels[0]
                else None
            )
            ref_logits = (
                np.stack([x["logits"] for x in labels], axis=0).astype(np.float32)
                if "logits" in labels[0]
                else None
            )
            return ref_top_k, ref_logits
        return None, None

    def _update_top_k(self, pred: np.ndarray, ref: np.ndarray) -> None:
        k = self.select_k
        pred, ref = pred[:, :k], ref[:, :k]
        self._topk_n += int(pred.shape[0])
        self._top1_exact += int(np.sum(pred[:, 0] == ref[:, 0]))
        self._ordered_exact += int(np.sum(np.all(pred == ref, axis=1)))
        # Order-insensitive set exact match via row-wise sorting
        self._set_exact += int(
            np.sum(np.all(np.sort(pred, axis=1) == np.sort(ref, axis=1), axis=1))
        )
        # Per-sample overlap ratio: |pred_set \u2229 ref_set| / k
        overlap = (pred[:, :, None] == ref[:, None, :]).any(axis=2).sum(axis=1) / float(k)
        self._overlap_sum += float(np.sum(overlap))

    def _update_logits(self, pred: np.ndarray, ref: np.ndarray) -> None:
        # Accumulate in float64 to avoid precision loss over large datasets
        p, r = pred.astype(np.float64), ref.astype(np.float64)
        diff = p - r
        self._logit_n += int(p.shape[0])
        self._logit_elems += int(diff.size)
        self._abs_err_sum += float(np.sum(np.abs(diff)))
        self._sq_err_sum += float(np.sum(diff * diff))
        denom = np.linalg.norm(p, axis=1) * np.linalg.norm(r, axis=1)
        cos = np.where(denom > 0, np.sum(p * r, axis=1) / np.where(denom > 0, denom, 1.0), 0.0)
        self._cosine_sum += float(np.sum(cos))
