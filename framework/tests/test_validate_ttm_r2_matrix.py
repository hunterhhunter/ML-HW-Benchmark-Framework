import csv
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.validate_ttm_r2_matrix import main, validate_matrix


DATASET_SHA = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"
CONFIG_SHA = "5e2367547c103e92cb8ebc63cbd5ad4d7bf83facad5a2a2ec261fa770ed659d5"
MODEL_SHA = "a706726a7eb01bbcb42994b7dcb3c06ea9557898dbae8d480eb04fe8ccb89710"
RBLN_SHA = "4159ce147a9d91524117b39eba67a706df1c5c987e3317a999e3992c2d3bf172"
ARIES_SHA = "208958c81f1c62ad47557158b788f7f758ac8ef634032286e7f304dac752e217"


def _row(target_id, mae, rmse, **overrides):
    values = {
        "run_id": f"{target_id}-run",
        "timestamp": "2000-01-02 00:00:00",
        "model_name": "ttm-r2",
        "target_id": target_id,
        "ttm_contract_id": "ttm-r2-etth1-ot-512-96-v1",
        "ttm_validation_scope": "full",
        "ttm_expected_windows": "240",
        "ttm_dataset_sha256": DATASET_SHA,
        "ttm_checkpoint_config_sha256": CONFIG_SHA,
        "ttm_checkpoint_model_sha256": MODEL_SHA,
        "ttm_artifact_sha256": "",
        "mobilint_saturation_elements": "",
        "mobilint_saturation_total": "",
        "MAE": str(mae),
        "RMSE": str(rmse),
        "Total Samples": "240",
    }
    values.update(overrides)
    return values


# Independent, synthetic device baselines for the test fixture.
SYNTHETIC_REFERENCE = {
    "furiosa-rngd-torch": {"MAE": 1, "RMSE": 2},
    "rbln-static": {"MAE": 3, "RMSE": 4},
    "mobilint-aries": {"MAE": 5, "RMSE": 6},
}


@pytest.fixture
def matrix_rows():
    return {
        "furiosa": _row("furiosa-rngd-torch", 1, 2),
        "rbln": _row("rbln-static", 3, 4, ttm_artifact_sha256=RBLN_SHA),
        "mobilint": _row(
            "mobilint-aries",
            5,
            6,
            ttm_artifact_sha256=ARIES_SHA,
            mobilint_saturation_elements="0",
            mobilint_saturation_total="122880",
        ),
    }


def _write_csv(path, rows):
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_matrix(tmp_path, rows):
    paths = {}
    for name, row in rows.items():
        path = tmp_path / f"{name}.csv"
        _write_csv(path, [row])
        paths[name] = path
    paths["reference"] = tmp_path / "reference.json"
    paths["reference"].write_text(json.dumps(SYNTHETIC_REFERENCE), encoding="utf-8")
    return paths


def _validate(paths):
    return validate_matrix(
        paths["furiosa"],
        paths["rbln"],
        paths["mobilint"],
        reference_json=paths["reference"],
    )


def test_matrix_passes_three_full_finite_device_runs(tmp_path, matrix_rows):
    paths = _write_matrix(tmp_path, matrix_rows)

    result = _validate(paths)

    assert result["status"] == "pass"
    assert set(result["targets"]) == {
        "furiosa-rngd-torch",
        "rbln-static",
        "mobilint-aries",
    }
    assert result["targets"]["mobilint-aries"]["saturation_elements"] == 0


def test_matrix_selects_latest_matching_ttm_row(tmp_path, matrix_rows):
    paths = _write_matrix(tmp_path, matrix_rows)
    older = dict(matrix_rows["furiosa"])
    older.update(
        timestamp="2000-01-01 00:00:00",
        run_id="older",
        **{"Total Samples": "1"},
    )
    unrelated = dict(matrix_rows["furiosa"])
    unrelated.update(
        timestamp="2000-01-03 00:00:00",
        run_id="unrelated",
        model_name="patchtst-etth1",
    )
    _write_csv(paths["furiosa"], [older, matrix_rows["furiosa"], unrelated])

    result = _validate(paths)

    assert result["targets"]["furiosa-rngd-torch"]["run_id"] == (
        "furiosa-rngd-torch-run"
    )


def test_matrix_rejects_smoke_or_saturated_aries(tmp_path, matrix_rows):
    matrix_rows["mobilint"]["ttm_validation_scope"] = "smoke"
    matrix_rows["mobilint"]["Total Samples"] = "239"
    matrix_rows["mobilint"]["mobilint_saturation_elements"] = "1"
    paths = _write_matrix(tmp_path, matrix_rows)

    with pytest.raises(ValueError, match=r"240.*saturation"):
        _validate(paths)


@pytest.mark.parametrize("target_name", ["furiosa", "rbln", "mobilint"])
def test_matrix_rejects_dataset_hash_mismatch(
    tmp_path, matrix_rows, target_name
):
    matrix_rows[target_name]["ttm_dataset_sha256"] = "wrong"
    paths = _write_matrix(tmp_path, matrix_rows)

    with pytest.raises(ValueError, match="dataset SHA-256"):
        _validate(paths)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("ttm_checkpoint_config_sha256", "checkpoint config SHA-256"),
        ("ttm_checkpoint_model_sha256", "checkpoint model SHA-256"),
    ],
)
def test_matrix_rejects_checkpoint_hash_mismatch(
    tmp_path, matrix_rows, field, message
):
    matrix_rows["furiosa"][field] = "wrong"
    paths = _write_matrix(tmp_path, matrix_rows)

    with pytest.raises(ValueError, match=message):
        _validate(paths)


@pytest.mark.parametrize(
    ("target_name", "message"),
    [("rbln", "RBLN artifact SHA-256"), ("mobilint", "ARIES artifact SHA-256")],
)
def test_matrix_rejects_artifact_hash_mismatch(
    tmp_path, matrix_rows, target_name, message
):
    matrix_rows[target_name]["ttm_artifact_sha256"] = "wrong"
    paths = _write_matrix(tmp_path, matrix_rows)

    with pytest.raises(ValueError, match=message):
        _validate(paths)


@pytest.mark.parametrize(
    ("field", "value"),
    [("MAE", ""), ("RMSE", "nan")],
)
def test_matrix_rejects_missing_or_nonfinite_quality_metric(
    tmp_path, matrix_rows, field, value
):
    matrix_rows["furiosa"][field] = value
    paths = _write_matrix(tmp_path, matrix_rows)

    with pytest.raises(ValueError, match=field):
        _validate(paths)


def test_matrix_rejects_wrong_target_id(tmp_path, matrix_rows):
    matrix_rows["rbln"]["target_id"] = "cpu"
    paths = _write_matrix(tmp_path, matrix_rows)

    with pytest.raises(ValueError, match="target_id.*rbln-static"):
        _validate(paths)


@pytest.mark.parametrize("field", ["MAE", "RMSE"])
def test_matrix_rejects_quality_outside_historical_tolerance(
    tmp_path, matrix_rows, field
):
    matrix_rows["rbln"][field] = "99.0"
    paths = _write_matrix(tmp_path, matrix_rows)

    with pytest.raises(ValueError, match=rf"{field}.*tolerance"):
        _validate(paths)


def test_cli_prints_one_json_summary_and_returns_zero(
    tmp_path, matrix_rows, capsys
):
    paths = _write_matrix(tmp_path, matrix_rows)

    exit_code = main(
        [
            "--furiosa-csv",
            str(paths["furiosa"]),
            "--rbln-csv",
            str(paths["rbln"]),
            "--mobilint-csv",
            str(paths["mobilint"]),
            "--reference-json",
            str(paths["reference"]),
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr()
    assert output.err == ""
    assert json.loads(output.out)["status"] == "pass"
    assert output.out.count("\n") == 1


def test_cli_prints_one_failure_json_and_returns_nonzero(
    tmp_path, matrix_rows, capsys
):
    matrix_rows["mobilint"]["mobilint_saturation_elements"] = "1"
    paths = _write_matrix(tmp_path, matrix_rows)

    exit_code = main(
        [
            "--furiosa-csv",
            str(paths["furiosa"]),
            "--rbln-csv",
            str(paths["rbln"]),
            "--mobilint-csv",
            str(paths["mobilint"]),
            "--reference-json",
            str(paths["reference"]),
        ]
    )

    assert exit_code == 1
    output = capsys.readouterr()
    assert output.err == ""
    assert json.loads(output.out)["status"] == "fail"
    assert output.out.count("\n") == 1


@pytest.mark.parametrize("invalid", ["", "[]", "{}", "null", "not-json"])
def test_matrix_rejects_invalid_reference(tmp_path, matrix_rows, invalid):
    paths = _write_matrix(tmp_path, matrix_rows)
    paths["reference"].write_text(invalid, encoding="utf-8")
    with pytest.raises(ValueError, match="reference"):
        _validate(paths)


@pytest.mark.parametrize("value", [None, True, "3", -1, float("inf"), float("nan")])
def test_matrix_rejects_bad_reference_metric(tmp_path, matrix_rows, value):
    paths = _write_matrix(tmp_path, matrix_rows)
    ref = json.loads(paths["reference"].read_text(encoding="utf-8"))
    ref["rbln-static"]["MAE"] = value
    paths["reference"].write_text(json.dumps(ref), encoding="utf-8")
    with pytest.raises(ValueError, match="reference MAE"):
        _validate(paths)


def test_matrix_rejects_incomplete_reference(tmp_path, matrix_rows):
    paths = _write_matrix(tmp_path, matrix_rows)
    ref = json.loads(paths["reference"].read_text(encoding="utf-8"))
    del ref["mobilint-aries"]["RMSE"]
    paths["reference"].write_text(json.dumps(ref), encoding="utf-8")
    with pytest.raises(ValueError, match="reference requires MAE and RMSE"):
        _validate(paths)


def test_matrix_uses_external_reference_without_echoing_it(tmp_path, matrix_rows):
    paths = _write_matrix(tmp_path, matrix_rows)
    ref = json.loads(paths["reference"].read_text(encoding="utf-8"))
    ref["rbln-static"]["RMSE"] = 12345
    paths["reference"].write_text(json.dumps(ref), encoding="utf-8")
    with pytest.raises(ValueError, match="RMSE tolerance") as error:
        _validate(paths)
    assert "12345" not in str(error.value)


def test_cli_rejects_missing_reference(tmp_path, matrix_rows, capsys):
    paths = _write_matrix(tmp_path, matrix_rows)
    args = [
        "--furiosa-csv", str(paths["furiosa"]),
        "--rbln-csv", str(paths["rbln"]),
        "--mobilint-csv", str(paths["mobilint"]),
    ]
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code != 0
    assert "--reference-json" in capsys.readouterr().err
    assert main(args + ["--reference-json", str(tmp_path / "absent.json")]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "fail"
