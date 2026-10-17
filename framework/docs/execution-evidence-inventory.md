# 실행 조합과 증거 현황

코드의 등록 상태와 실장비 검증을 구분한다. 모델, target, artifact, 실행 모드별로 아래 항목을 확인한다.

## 이 표의 범위와 판정 방법

[`targets.py`](../src/core/targets.py)의 target 등록과 [`model_profiles.py`](../src/core/model_profiles.py)의 모델 등록은 실행 조합의 후보를 만든다. 특정 모델·artifact·mode가 실제 장치에서 동작하거나 품질 기준을 통과했다는 증거는 아니다. 같은 모델 이름에도 원천 checkpoint, 벤더 artifact, 입력과 출력 계약이 다를 수 있다.

각 행은 다음 게이트를 따로 읽는다.

| 게이트 | 이 문서에서 확인하는 것 |
|---|---|
| 산출물 `A` | 해당 장치용 파일 또는 준비 디렉터리의 신원·SHA-256·필수 sidecar가 기록됐는가. 해시 기록만으로 현재 파일의 존재를 보장하지 않는다. |
| 컴파일 `C` | 해당 graph의 전체 컴파일 완료 증거가 있는가. 제공받은 precompiled 파일은 `제공`으로 적고 현지 컴파일 성공으로 바꾸지 않는다. |
| 실장비 `D` | 실제 장치가 유효한 출력을 반환하고 실행이 종료됐는가. 작은 smoke와 전체 실행은 구분한다. |
| 태스크 품질 `Q` | 고정 데이터·evaluator에서 지표를 계산했는가. `quality_status=passed`는 평가 실행과 표본 검증을 뜻하며, 사전 정확도 허용 기준의 승인은 별개다. |
| 전체 실행 `F` | 명시한 표본·요청이 완료되고 결과가 저장됐는가. `runtime-only`의 전체 완료는 품질 포함 전체 검증이 아니다. |
| 전력 `P` | 측정점·시간 경계·원시 trace가 확인됐는가. 시스템 DC 입력 전력을 NPU 단독 전력으로 부르지 않는다. |

`미수집`은 실패나 미지원을 뜻하지 않는다. 비동기 schema v1 완료 처리량, schema v2 Runtime-call 반환 처리량, 동기 `e2e`의 Runtime-call latency와 System E2E는 각각 측정 구간이 다르다. [비동기 측정 가이드](../../docs/async-inference-queue.md)를 따른다.

## 코드에 등록된 범위

기준 코드에는 target **15개**, 기본 모델 프로필 **14개**와 이름 별칭 **4개**가 있다. 아래 `native async`는 target capability의 선언값이다. 모델별 지원이나 SDK의 실제 동시 실행 능력을 뜻하지 않는다.

| target | runtime / artifact 형식 | target compiler | `native_async` 선언 |
|---|---|---|---|
| `cpu` | `onnxruntime` / ONNX | 없음 | 없음 |
| `cuda` | `onnxruntime` / ONNX | 없음 | 없음 |
| `vllm-cpu` | `vllm` / HF 모델 | 없음 | 없음 |
| `vllm-cuda` | `vllm` / HF 모델 | 없음 | 없음 |
| `furiosa-rngd` | `furiosa_llm` / FXB | 없음 | 있음 |
| `furiosa-rngd-torch` | `furiosa_torch` / PyTorch 모델 | 없음; runtime 경로에서 strict compile | 없음 |
| `rbln-static` | `rbln` / RBLN | 없음 | 있음 |
| `rbln-vllm` | `rbln_vllm` / 준비된 RBLN LLM 디렉터리 | 없음 | 있음 |
| `mobilint-aries` | `mobilint` / MXQ | 없음 | 있음 |
| `mobilint-regulus` | `mobilint` / MXQ | 없음 | 있음 |
| `mobilint-aries-llm` | `mobilint_llm` / 준비된 Model Zoo 디렉터리 | 없음 | 없음 |
| `hailo8` | `hailort` / HEF | 없음 | 있음 |
| `hailo10h` | `hailort` / HEF | 없음 | 있음 |
| `deepx` | `deepx` / DXNN | `deepx` | 있음 |
| `vendor_mock_npu` | `mock_npu` / mockbin | `mock_npu` | 없음 |

기본 프로필은 `resnet50`, `yolov5m`, `yolov8m`, `yolov8m-seg`, `yolov8m-pose`, `yolov8s-seg`, `yolov8s-pose`, `bert-base-uncased`, `bert-base-uncased-squad-v1`, `patchtst-fm-r1`, `patchtst-etth1`, `ttm-r2`, `llama-3.1-8b`, `llama-3.2-3b`다. `yolov8m_seg`, `yolov8-seg-m`, `yolov8m_pose`, `yolov8-pose-m`은 기존 프로필을 가리키는 별칭이며 독립 검증 조합으로 세지 않는다. 프로필에 있는 기본 ONNX·데이터 경로를 벤더 HEF·DXNN·MXQ·RBLN·FXB의 출처로 추정하지 않는다.

## 엣지 artifact 식별자

아래 SHA-256으로 실행할 artifact를 확인한다. 실제 파일은 별도로 준비한다.

| ID | target / 모델 | 형식 | 기록된 SHA-256 | 준비·컴파일 게이트 `A / C` |
|---|---|---|---|---|
| H8-R | `hailo8` / `resnet50` | HEF | `6dc70520ce6306ff1082041d1e796ff3165813e1e003603019c9e27cc11de55c` | hash 기록 / 벤더 제공 |
| H8-Y | `hailo8` / `yolov5m` | HEF | `f26aa85836d94a4b37639ee031e374389ba5fa47a2f8c3d7e5369bf625f0f3a1` | hash 기록 / 벤더 제공 |
| H8-P | `hailo8` / `yolov8s-pose` | HEF | `456f96e5ed7674796d403d9fa24ff06e2aab37d274a846d6e5fff54da81d2859` | hash 기록 / 벤더 제공 |
| D-R | `deepx` / `resnet50` | DXNN | `c95e4d35430957c3d9faa524a719fdbd276602e575c8b1f9731cbc28311ba7ee` | hash 기록 / 벤더 제공; 이 run에서 DX-COM 미수행 |
| D-Y | `deepx` / `yolov5m` | DXNN | `7a5c213eefbd424651d15c59b5d063da3c9d1073d34c19e3ea579504850edd61` | hash 기록 / 벤더 제공; 이 run에서 DX-COM 미수행 |
| D-P | `deepx` / `yolov8s-pose` | DXNN | `65a96d04728f4ba3be1e28ef59c616811e57ce43e55bc31ce49c21655c6a20b4` | hash 기록 / 벤더 제공; 이 run에서 DX-COM 미수행 |
| H10-R | `hailo10h` / `resnet50` | HEF | `9ecbca3ac07420968fdd013bd82597483f5b8a1a9839c22ab92c0a995e93ab50` | hash 기록 / 벤더 제공 |
| H10-Y | `hailo10h` / `yolov5m` | HEF | `92893bad750a4d7384817402ee5b447e05f2eaf4fb7c9933afae8cb2457a3dba` | hash 기록 / 벤더 제공 |
| H10-P | `hailo10h` / `yolov8s-pose` | HEF | `d6cebc9a7bfc71d711000aa7d23b2e1a8aa634cbd90279df110a51d5309b1c58` | hash 기록 / 벤더 제공 |
| R-R | `mobilint-regulus` / `resnet50` | MXQ | `ca967bb5b972a7cb38f1bf490ca335630b8d5710d4a916432587032a87b85fd0` | hash 기록 / 현지 compiler attempt 별도 |
| R-Y | `mobilint-regulus` / `yolov5m` | MXQ | `45da2a948a54085743b0fdb88fa50a6d34d457919d84e68e45f8fc6857a22dde` | hash 기록 / 현지 compiler attempt 별도 |
| R-P | `mobilint-regulus` / `yolov8s-pose` | MXQ | `5164d64d326ab963db45313e46a42707a6763ef57c591e9db611d6ccfb9f3170` | hash 기록 / 현지 compiler attempt 별도 |

`A`의 hash 기록과 `C`의 compiler attempt·원천 모델·calibration 연결은 다음 모델별 실행 명세에서 파일 단위로 확정한다. 같은 모델명에 다른 파일을 대입하면 이 표의 실행 증거가 이어지지 않는다.

## 실행 증거 확인 절차

모델·target·artifact·mode별로 원본 CSV와 상세 기록의 실행 ID를 맞춘다. `vendor_native_e2e`와 프레임워크 `e2e`를 구분한다. 서버 LLM의 `generate()` 시간은 정적 모델의 Runtime-call 지연시간과 분리해 기록한다.

TTM-R2의 입력과 모델은 [고정 계약](ttm-r2-framework.md#고정-계약)을 따른다. 서버별 준비 절차는 [중앙 검증 현황](cross-npu-model-validation.md)을 참고한다.

아래는 모델별 확인 항목이다.

| 문서상 조합 | 확인된 위치 | 이 증거표에 남은 일 |
|---|---|---|
| ONNX Runtime `cpu`/`cuda`의 ResNet·YOLO·BERT·PatchTST | [사용 안내](../README.md#지원-모델), [기본 프로필](../src/core/model_profiles.py) | 모델별 ONNX hash, 실행 CSV와 정확도 조건을 결합. CUDA provider 나열과 실제 GPU 실행을 구분 |
| `rbln-static`의 `resnet50`, `yolov5m`, SST-2 BERT, `patchtst-fm-r1` | [RBLN artifact 계약과 예제](rbln-setup.md#5-model-contract) | 각 최종 RBLN·sidecar hash, 실장비 run ID·표본·평가 범위를 확인 |
| `mobilint-aries`의 `resnet50`, `yolov5m`, SST-2 BERT, `patchtst-etth1` | [ARIES 실행 예제](../../docs/mobilint-aries-transformers.md#5-static-transformer-실행), [컴파일 시도 기록](../../docs/mobilint-compilation-experiments.md) | model-specific MXQ·host weights·compiler attempt와 현재 CLI 결과를 연결. |
| `yolov8m`, `yolov8m-seg`, `yolov8m-pose`, `yolov8s-seg` | [기본 프로필](../src/core/model_profiles.py) | target·artifact별 실제 출력 ABI, decoder, evaluator, run 원본을 확인 |
| `vllm-cpu`, `vllm-cuda` | [target registry](../src/core/targets.py) | 환경별 준비 모델과 실제 생성 run을 확인 |
| `vendor_mock_npu` | [target registry](../src/core/targets.py) | SDK 없는 구조 시험으로 유지; 실장비 결과로 표시하지 않음 |

- 계측 지점과 시간 경계가 같은 전력만 비교한다. 누락된 전력값은 비워 둔다.
- 각 실행의 코드 revision, 명령, SDK/driver, 모델 원천·compiler recipe, artifact SHA-256, 데이터 manifest, CSV·details·trace, 종료·오류 카운터와 전력 측정점을 함께 보관한다.

새로 측정할 때는 기존 원본을 보존하고 날짜·revision·환경·실행 ID를 로컬 기록에 추가한다. 각 조합에서 확인한 게이트와 미수집 게이트를 구분한다.
