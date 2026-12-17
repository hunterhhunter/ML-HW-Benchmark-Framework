"""Massive MIMO 안테나 선택(Antenna Selection) 모델용 출력 디코더(Adapter) 모듈.
표준 디코딩 출력 규격 (Canonical decoded payload):
    {
        "logits": np.ndarray, shape=(B, num_antennas), dtype=float32
        "top_k_indices": np.ndarray, shape=(B, select_k), dtype=int64
    }
"""

from __future__ import annotations

import abc
from collections.abc import Mapping
from typing import Any, Dict

import numpy as np


# Decoder -> Evaluator 간 약속된 표준 출력 딕셔너리 키 상수
LOGITS_KEY = "logits"
TOP_K_KEY = "top_k_indices"


def _validate_positive_int(value: Any, name: str) -> int:
    """select_k, num_antennas 등이 양의 정수인지 검증"""
    # 파이썬에서 bool은 int의 서브클래스이므로(True == 1) 먼저 차단
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a positive integer, got {value!r}"
        ) from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer, got {parsed}")
    return parsed


class AntennaSelectionDecoder(abc.ABC):
    """안테나 선택 런타임 출력을 표준 형식으로 변환하는 추상 어댑터 베이스 클래스."""

    def __init__(
        self,
        *,
        select_k: int = 8,
        num_antennas: int | None = None,
        output_name: str | None = None,
    ) -> None:
        # select_k: 최종 선택할 상위 안테나 개수 (mMIMO 16->8 기준 기본값 8)
        self.select_k = _validate_positive_int(select_k, "select_k")
        # num_antennas: 기대하는 전체 안테나(출력 채널) 수 (None이면 채널 수 검증 생략)
        self.num_antennas = (
            None
            if num_antennas is None
            else _validate_positive_int(num_antennas, "num_antennas")
        )
        if self.num_antennas is not None and self.select_k > self.num_antennas:
            raise ValueError(
                f"select_k ({self.select_k}) cannot exceed "
                f"num_antennas ({self.num_antennas})"
            )
        # output_name: 특정 출력 텐서 이름 지정 (예: "mmimo/conv3"). None이면 단일 출력 자동 선택
        self.output_name = output_name

    @abc.abstractmethod
    def decode(self, outputs: Mapping[str, Any]) -> Dict[str, np.ndarray]:
        """백엔드별 raw 출력 딕셔너리를 표준 안테나 선택 출력으로 변환합니다."""

    def result_metadata(self) -> Dict[str, Any]:
        """벤치마크 결과 저장(result_store)에 기록할 디코더 메타데이터를 반환합니다."""
        return {}

    def _select_output_array(self, outputs: Mapping[str, Any]) -> np.ndarray:
        """런타임 출력 딕셔너리에서 디코딩 대상 텐서 하나를 추출합니다."""
        if not outputs:
            raise ValueError(
                "AntennaSelectionDecoder received an empty outputs mapping."
            )
        # 1순위: 지정된 출력 이름이 존재하면 해당 텐서를 사용
        if self.output_name is not None and self.output_name in outputs:
            return np.asarray(outputs[self.output_name])
        # 2순위: 출력이 1개뿐이면 이름에 무관하게 사용 (다른 NPU/HEF 확장 시 이름 차이 흡수)
        if len(outputs) == 1:
            return np.asarray(next(iter(outputs.values())))
        available = sorted(str(key) for key in outputs.keys())
        raise ValueError(
            "AntennaSelectionDecoder expected a single output tensor or "
            f"matching output_name={self.output_name!r}, got {available}."
        )

    def _finalize_logits(self, logits: np.ndarray) -> Dict[str, np.ndarray]:
        """2D (B, C) logits를 float32로 정규화하고 내림차순 Top-K 안테나 인덱스를 추출합니다."""
        # uint8 등 비부호 정수 텐서에 -scores를 적용하면 언더플로우가 발생하므로 반드시 float32로 변환
        scores = np.ascontiguousarray(logits, dtype=np.float32)
        if scores.ndim != 2:
            raise ValueError(
                "Normalized antenna selection logits must have shape "
                f"(B, num_antennas), got {scores.shape}."
            )
        antenna_count = int(scores.shape[1])
        if self.num_antennas is not None and antenna_count != self.num_antennas:
            raise ValueError(
                f"Expected {self.num_antennas} antenna scores, "
                f"got shape {scores.shape}."
            )
        if antenna_count < self.select_k:
            raise ValueError(
                f"Cannot select top-{self.select_k} antennas from "
                f"{antenna_count} scores."
            )
        # 점수 내림차순 정렬 후 상위 select_k개 인덱스 추출 (kind="stable"로 동점 시 낮은 인덱스 우선 보장)
        top_k = np.argsort(-scores, axis=1, kind="stable")[
            :, : self.select_k
        ].astype(np.int64, copy=False)
        return {
            LOGITS_KEY: scores,
            TOP_K_KEY: np.ascontiguousarray(top_k, dtype=np.int64),
        }


class RawAntennaSelectionDecoder(AntennaSelectionDecoder):
    """ONNX Runtime(CPU/CUDA) 및 표준 1D/2D logits 출력 백엔드용 어댑터."""

    def decode(self, outputs: Mapping[str, Any]) -> Dict[str, np.ndarray]:
        raw = self._select_output_array(outputs)
        if raw.ndim == 1:
            # 단일 샘플 (C,) -> (1, C)
            logits = raw.reshape(1, raw.shape[0])
        elif raw.ndim == 2:
            # 표준 배치 (B, C)
            logits = raw
        else:
            raise ValueError(
                "RawAntennaSelectionDecoder expects 1D (C,) or 2D (B, C) "
                f"logits, got shape {raw.shape}."
            )
        return self._finalize_logits(logits)

    def result_metadata(self) -> Dict[str, Any]:
        return {
            "antenna_selection_decoder": "raw-logits-v1",
            "antenna_selection_top_k": self.select_k,
        }


class HailoAntennaSelectionDecoder(AntennaSelectionDecoder):
    """HailoRT(Hailo-8 / Hailo-10H) mMIMO HEF 출력 전용 어댑터.

    Hailo HEF는 FC 계열 출력을 주로 NHWC 4D `(B, 1, 1, C)` 또는
    배치 축이 없는 3D `(1, 1, C)` 형태로 반환하며, 컴파일 버전에 따라
    `(B, C)` / `(C,)` 평탄 출력으로 나올 수도 있습니다.
    """

    def decode(self, outputs: Mapping[str, Any]) -> Dict[str, np.ndarray]:
        raw = self._select_output_array(outputs)
        if raw.ndim == 4 and raw.shape[1] == 1 and raw.shape[2] == 1:
            # Hailo NHWC 배치 출력: (B, 1, 1, C) -> (B, C)
            logits = raw.reshape(raw.shape[0], raw.shape[3])
        elif raw.ndim == 3 and raw.shape[0] == 1 and raw.shape[1] == 1:
            # 배치 축이 없는 단일 NHWC 출력: (1, 1, C) -> (1, C)
            logits = raw.reshape(1, raw.shape[2])
        elif raw.ndim == 2:
            logits = raw
        elif raw.ndim == 1:
            logits = raw.reshape(1, raw.shape[0])
        else:
            raise ValueError(
                "HailoAntennaSelectionDecoder expects NHWC (B, 1, 1, C), "
                f"(1, 1, C), or flat (B, C)/(C,) logits, got shape {raw.shape}."
            )
        return self._finalize_logits(logits)

    def result_metadata(self) -> Dict[str, Any]:
        return {
            "antenna_selection_decoder": "hailo-nhwc-logits-v1",
            "antenna_selection_top_k": self.select_k,
        }
