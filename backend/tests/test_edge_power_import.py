"""Selected power archive rows become a separate web-readable result source."""

# All benchmark values in these tests are synthetic.
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.edge_power_import import convert_selected_results


def fixture(tmp_path, *, quality="62.25", service_p99=8.3756):
    archive = tmp_path / "archive"
    case = archive / "edge-power/hailo8/async-runtime-return-w4/resnet50"
    case.mkdir(parents=True)
    with (case / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "run_id", "timestamp", "model_name", "task", "backend", "device", "target_id",
            "batch_size", "warmup_runs", "inference_mode", "scenario", "worker_count",
            "async_run_status", "quality_status", "quality_Top-1 Accuracy", "details_path",
            "async_measurement_boundary", "async_runtime_ready_latency_p50_ms",
            "async_runtime_ready_latency_p95_ms", "async_runtime_ready_latency_p99_ms",
            "async_queue_wait_p99_ms", "async_service_time_p99_ms",
        ])
        writer.writeheader()
        writer.writerow({
            "run_id": "abc00001", "timestamp": "2000-01-01 00:00:00", "model_name": "resnet50",
            "task": "IMAGE_CLASSIFICATION", "backend": "hailort", "device": "device0",
            "target_id": "hailo8", "batch_size": "1", "warmup_runs": "10",
            "inference_mode": "async_queue", "scenario": "offline", "worker_count": "4",
            "async_run_status": "valid", "quality_status": "passed",
            "quality_Top-1 Accuracy": quality,
            "details_path": "resnet50/details/abc00001.json",
            "async_measurement_boundary": "framework_runtime_call_return",
            "async_runtime_ready_latency_p50_ms": "41.2504",
            "async_runtime_ready_latency_p95_ms": "65.1254",
            "async_runtime_ready_latency_p99_ms": "72.1256",
            "async_queue_wait_p99_ms": "63.7504",
            "async_service_time_p99_ms": "8.3756",
        })
    (case / "details").mkdir()
    (case / "details/abc00001.json").write_text(json.dumps({
        "run_id": "abc00001",
        "async_measurement_boundary": "framework_runtime_call_return",
        "timing_ms": {"service_time": {"count": 256, "mean": 6.1254, "p99": service_p99}},
    }))
    (case / "power-summary.json").write_text(json.dumps({
        "runtime_run_id": "abc00001", "measurement_boundary": "framework_runtime_call_return",
        "completed_samples": 256, "throughput_samples_per_sec": 320.125,
        "idle_baseline_W": 8.25, "inference": {"mean_power_W": 10.81},
        "delta_mean_W": 2.56,
        "incremental_energy_J_per_sample": 0.007996876220226474,
    }))
    (case / "sensor.csv").write_text("timestamp,power_w\n")
    (case / "markers.csv").write_text("timestamp,phase\n")
    selected = tmp_path / "selected-results.csv"
    with selected.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "platform", "mode", "model", "run_id", "samples", "batch_size", "worker_count",
            "measurement_boundary", "throughput_samples_per_sec", "idle_median_w",
            "inference_mean_w", "incremental_mean_w", "incremental_j_per_sample",
            "quality_metric", "quality_value", "power_scope", "source_case", "selected_case",
        ])
        writer.writeheader()
        writer.writerow({
            "platform": "hailo8", "mode": "async-runtime-return-w4", "model": "resnet50",
            "run_id": "abc00001", "samples": "256", "batch_size": "1", "worker_count": "4",
            "measurement_boundary": "framework_runtime_call_return",
            "throughput_samples_per_sec": "320.125", "idle_median_w": "8.25",
            "inference_mean_w": "10.81", "incremental_mean_w": "2.56",
            "incremental_j_per_sample": "0.007996876220226474", "quality_metric": "Top-1 Accuracy",
            "quality_value": "62.25", "power_scope": "jetson_dc_input",
            "source_case": "results/original/resnet50",
            "selected_case": "edge-power/hailo8/async-runtime-return-w4/resnet50",
        })
    return selected, archive


def append_e2e_case(selected: Path, archive: Path) -> None:
    case = archive / "edge-power/deepx/system-e2e/resnet50"
    case.mkdir(parents=True)
    with (case / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "run_id", "timestamp", "model_name", "task", "backend", "device", "target_id",
            "batch_size", "warmup_runs", "inference_mode", "Top-1 Accuracy",
            "Average Latency (ms)", "P99 Latency (ms)",
        ])
        writer.writeheader()
        writer.writerow({
            "run_id": "e2e-fixture", "timestamp": "2000-01-01 01:00:00", "model_name": "resnet50",
            "task": "IMAGE_CLASSIFICATION", "backend": "deepx", "device": "npu0",
            "target_id": "deepx", "batch_size": "1", "warmup_runs": "10",
            "inference_mode": "e2e", "Top-1 Accuracy": "68.25",
            "Average Latency (ms)": "2.1257",
            "P99 Latency (ms)": "2.8752",
        })
    (case / "power-summary.json").write_text(json.dumps({
        "measurement_boundary": "system_e2e_after_warmup_including_evaluator_compute",
        "completed_samples": 256, "throughput_samples_per_sec": 160.125,
        "idle_median_w": 10.0, "inference": {"mean_w": 13.0},
        "incremental_mean_w": 3.0, "incremental_j_per_sample": 0.01873536299765808,
    }))
    (case / "sensor.csv").write_text("timestamp,power_w\n")
    (case / "markers.csv").write_text("timestamp,phase\n")
    with selected.open("a", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "deepx", "system-e2e", "resnet50", "e2e-fixture", "256", "1", "",
            "system_e2e_after_warmup_including_evaluator_compute", "160.125",
            "10.0", "13.0", "3.0", "0.01873536299765808", "Top-1 Accuracy", "68.25",
            "jetson_dc_input", "results/original/resnet50",
            "edge-power/deepx/system-e2e/resnet50",
        ])


def test_converts_verified_power_row_into_web_result_without_mixing_quality_and_throughput(tmp_path):
    selected, archive = fixture(tmp_path)
    output = tmp_path / "web-results.csv"

    assert convert_selected_results(selected, archive, output) == 1
    with output.open(newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["run_id"] == "abc00001"
    assert row["model_name"] == "resnet50"
    assert row["target_id"] == "hailo8"
    assert row["inference_mode"] == "async_queue"
    assert row["result_dataset"] == "edge_power_selected"
    assert row["measurement_boundary"] == "framework_runtime_call_return"
    assert row["throughput_samples_per_sec"] == "320.125"
    assert row["incremental_j_per_sample"] == "0.007996876220226474"
    assert row["Top-1 Accuracy"] == "62.25"
    assert "quality_value" not in row
    assert row["power_scope"] == "jetson_dc_input"
    assert row["selected_case"] == "edge-power/hailo8/async-runtime-return-w4/resnet50"
    assert row["async_runtime_ready_latency_p50_ms"] == "41.2504"
    assert row["async_runtime_ready_latency_p95_ms"] == "65.1254"
    assert row["async_runtime_ready_latency_p99_ms"] == "72.1256"
    assert row["async_queue_wait_p99_ms"] == "63.7504"
    assert row["async_service_time_p99_ms"] == "8.3756"
    assert row["async_service_time_mean_ms"] == "6.1254"
    assert row["latency_boundary"] == "worker_executor_execute"


def test_rejects_quality_mismatch_without_publishing_csv(tmp_path):
    selected, archive = fixture(tmp_path, quality="70.00")
    output = tmp_path / "web-results.csv"

    with pytest.raises(ValueError, match="quality"):
        convert_selected_results(selected, archive, output)
    assert not output.exists()


def test_rejects_async_service_time_p99_mismatch_without_publishing_csv(tmp_path):
    selected, archive = fixture(tmp_path, service_p99=12.0)
    output = tmp_path / "web-results.csv"

    with pytest.raises(ValueError, match="service_time p99"):
        convert_selected_results(selected, archive, output)
    assert not output.exists()


def test_web_selection_keeps_both_modes_and_their_distinct_latencies(tmp_path):
    selected, archive = fixture(tmp_path)
    append_e2e_case(selected, archive)
    output = tmp_path / "web-results.csv"

    assert convert_selected_results(selected, archive, output) == 2
    with output.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    by_mode = {row["mode"]: row for row in rows}
    assert by_mode["async-runtime-return-w4"]["worker_count"] == "4"
    assert by_mode["async-runtime-return-w4"]["latency_boundary"] == "worker_executor_execute"
    assert by_mode["async-runtime-return-w4"]["async_runtime_ready_latency_p50_ms"] == "41.2504"
    assert by_mode["async-runtime-return-w4"]["async_runtime_ready_latency_p99_ms"] == "72.1256"
    assert by_mode["system-e2e"]["run_id"] == "e2e-fixture"
    assert by_mode["system-e2e"]["latency_boundary"] == "runtime_call"
    assert by_mode["system-e2e"]["Average Latency (ms)"] == "2.1257"
    assert by_mode["system-e2e"]["P99 Latency (ms)"] == "2.8752"
