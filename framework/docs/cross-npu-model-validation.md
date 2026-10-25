# Cross-NPU Transformer·시계열 모델 검증 현황

이 문서는 2026-09-26까지 Furiosa RNGD, Rebellions CA22, Mobilint ARIES에서
확인한 Llama 3.1 8B, Llama 3.2 3B, BERT SQuAD v1, IBM Granite TTM-R2의
검증 상태를 한곳에서 조회하기 위한 중앙 ledger다. 상세 컴파일 및 실행 절차는
벤더별 문서에 유지하고, 이 문서에는 공통 판정 기준, 비교 경계, 증거 수준과
아직 확보하지 못한 항목만 기록한다.

이 표의 목적은 지원 여부를 한 단어로 축약하는 것이 아니다. artifact가 존재한다는
사실, 컴파일, 실장비 실행, 태스크 품질, full benchmark와 전력 측정을 서로 다른
게이트로 판정한다.

## 1. 상태 용어

| 상태 | 의미 |
|---|---|
| `artifact_verified` | artifact가 존재하고 요구되는 경우 SHA-256 또는 manifest를 확인했다. |
| `compiled` | 해당 모델 전체 graph 또는 벤더 artifact 컴파일이 완료됐다. dry-run이나 부분 graph 성공은 제외한다. |
| `device_smoke_passed` | 실제 NPU에서 하나 이상의 유효한 출력이 반환되고 프로세스가 정상 종료됐다. |
| `task_quality_measured` | 고정 evaluator로 태스크 품질을 계산했다. sample 수와 metric 정의를 함께 읽어야 한다. |
| `full_benchmark_passed` | 사전에 정한 전체 sample 수, 결과 저장, 오류 회계와 종료 조건을 모두 만족했다. |
| `conditional` | 실행은 확인했으나 공식 지원 구성, production preset 또는 동일한 측정 계약이 아니다. |
| `legacy_evidence` | 현재 strict attempt schema 또는 현재 `main.py` 이전에 얻은 결과다. 현재 결과처럼 승격하지 않는다. |
| `blocked` | 다음 게이트로 진행하는 데 필요한 코드, sidecar, evaluator 또는 artifact가 없다. |
| `evidence_pending` | 성공 실행이 보고됐지만 이 중앙 ledger에 run ID, CSV, 로그, hash가 아직 묶이지 않았다. |

`parity_failed`는 태스크 품질 실패와 동의어가 아니다. 같은 입력에 대한 CPU와 NPU
tensor가 지정된 `rtol`/`atol` 안에서 일치하지 않았다는 진단 결과다. 운영 성공과
태스크 품질은 각각 별도로 판정한다.

## 2. 모델 × NPU 현황

| 모델 | Furiosa RNGD | Rebellions CA22 | Mobilint ARIES |
|---|---|---|---|
| Llama 3.1 8B | `full_benchmark_passed`, `device_smoke_passed` | `device_smoke_passed`, `conditional` | `device_smoke_passed` |
| Llama 3.2 3B | `full_benchmark_passed`, `conditional` | `device_smoke_passed`, `conditional` | `evidence_pending` |
| BERT SQuAD v1 | `compiled`, `device_smoke_passed`, `task_quality_measured` | `artifact_verified`, `compiled`, `device_smoke_passed`, `blocked` | `legacy_evidence`, `task_quality_measured` |
| TTM-R2 | `full_benchmark_passed`, `parity_failed` | `artifact_verified`, `full_benchmark_passed`, `parity_failed` | `artifact_verified`, `full_benchmark_passed` |

따라서 “네 모델이 세 NPU에서 모두 실행됐다”는 운영 요약은 사용할 수 있지만,
“네 모델 모두 세 NPU에서 동일한 범위의 full 품질·성능 검증을 마쳤다”거나
“동일 정밀도와 동일 공식 지원 구성으로 비교했다”고 표현하면 안 된다.

조건이 다른 lifecycle smoke만으로 벤더별 latency, throughput 또는 생성 품질을 비교하지 않는다.

### 2.1 서버 실행과 artifact 준비 방식

| 모델 | Furiosa RNGD | Rebellions CA22 | Mobilint ARIES |
|---|---|---|---|
| Llama 3.1 8B | Furiosa 배포 AOT artifact를 `furiosa-rngd`로 실행 | 기존 one-NPU seq512 준비 디렉터리를 `rbln-vllm`로 실행. `unsupported_single_npu_experiment` 유지 | 공식 Model Zoo W4V8 snapshot을 `mobilint-aries-llm`로 실행 |
| Llama 3.2 3B | 로컬 checkpoint에서 만든 custom FXB를 `furiosa-rngd`로 실행. nearest-preset fallback이므로 조건부 | Optimum RBLN one-NPU seq512 준비 디렉터리를 `rbln-vllm`로 실행. 비공식 단일 NPU 실험 | 공식 Model Zoo snapshot을 `mobilint-aries-llm`로 실행 |
| BERT SQuAD v1 | 로컬 checkpoint를 `furiosa-rngd-torch` 첫 추론에서 strict compile | offline으로 만든 3-input seq384 `.rbln`과 출력순서 sidecar를 `rbln-static`으로 실행 | task-specific `.mxq`와 `weight_dict.pth`를 `mobilint-aries`로 실행. token-to-embedding은 host 경계 |
| TTM-R2 | 로컬 checkpoint를 `furiosa-rngd-torch --compile`로 strict compile | 검증된 `.rbln`을 `rbln-static`으로 실행 | 검증된 `.mxq`와 semantic tensor adapter를 `mobilint-aries`로 실행 |

가상환경과 binary를 세 벤더에서 같게 만드는 방식이 아니라, 벤더별 SDK 환경에서
동일 모델 의미·데이터·입출력 계약과 System E2E 경계를 고정한다. 공통 CLI는
`src/main.py`이고, Llama는 `--model-path`/`--tokenizer-path`, static BERT와 TTM-R2는
`--artifact`, Furiosa Torch 모델은 `--model-path`를 전달한다.

Furiosa에서 `cv2`가 필요 없는 태스크를 실행할 수 있도록 각 태스크에서 필요한 의존성만 불러온다.

## 3. 검증 환경 snapshot

가상환경은 벤더 SDK마다 분리한다. 동일 Python package 집합은 공정성 조건이 아니며,
각 벤더가 요구하는 SDK를 사용하되 모델 의미와 측정 경계를 고정한다.

| 경로 | 확인된 핵심 환경 | 적용 범위와 주의사항 |
|---|---|---|
| Furiosa-LLM | Python 3.12.13, `furiosa-llm==2026.3.0`, PyTorch 2.5.1 계열 | Llama 3.1/3.2. BERT·TTM-R2용 Furiosa Torch 환경과 분리한다. |
| Furiosa Torch | Python 3.12.13, `torch==2.10.0+cpu`, `furiosa-torch==2026.3.0`, `transformers==4.57.6`, `numpy==2.5.1` | BERT SQuAD v1과 TTM-R2의 strict compile·smoke 검증에 사용한다. |
| Rebellions vLLM | Python 3.10.12, `rebel-compiler==0.11.0`, `optimum-rbln==0.11.0.post1`, `vllm-rbln==0.11.0`, `torch==2.11.0+cpu`, `transformers==5.8.1` | Llama one-card 실험. 공식 지원 구성은 두 모델 모두 8 NPU다. |
| Rebellions static | 서버의 `.venv-rbln` | BERT와 TTM-R2 precompiled `.rbln` 실행. 이 중앙 snapshot에는 전체 package freeze가 아직 없다. |
| Mobilint | 서버의 `.venv-mobilint` | BERT, TTM-R2, Llama 실행. BERT legacy 기록은 qbruntime 1.3.2, driver 1.13.0이다. 현재 전체 package freeze는 미수집이다. |

현재 저장소의 `framework/requirements-furiosa-torch.txt`와 환경 계약 테스트는
`transformers==5.1.0`을 고정한다. 반면 최근 서버 실측에서 BERT SQuAD v1과
TTM-R2를 함께 통과한 환경은 4.57.6이다. 이 불일치는 문서에서 숨기지 않으며,
requirements와 테스트 pin 변경은 별도 환경 계약 변경으로 수행한다.

## 4. TTM-R2 공통 계약과 결과

아래 계약은 TTM-R2의 240-window 검증에 적용한다.

| 항목 | 고정값 |
|---|---|
| checkpoint | `ibm-granite/granite-timeseries-ttm-r2` 로컬 snapshot |
| 입력 / 출력 | FP32 `[1,512,1]` / FP32 `[1,96,1]` |
| 데이터 | ETTh1 `OT`, test split, stride 1, 240 windows |
| contract ID | `ttm-r2-etth1-ot-512-96-v1` |
| `config.json` SHA-256 | `5e2367547c103e92cb8ebc63cbd5ad4d7bf83facad5a2a2ec261fa770ed659d5` |
| `model.safetensors` SHA-256 | `a706726a7eb01bbcb42994b7dcb3c06ea9557898dbae8d480eb04fe8ccb89710` |
| `ETTh1.csv` SHA-256 | `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066` |
| RBLN artifact SHA-256 | `4159ce147a9d91524117b39eba67a706df1c5c987e3317a999e3992c2d3bf172` |
| ARIES artifact SHA-256 | `208958c81f1c62ad47557158b788f7f758ac8ef634032286e7f304dac752e217` |

strict tensor parity와 MAE/RMSE는 별도로 판정한다. 실행 절차와 `--reference-json`
기준 파일 형식은 [TTM-R2 3종 NPU 검증 절차](ttm-r2-framework.md)를 따른다.

## 5. BERT SQuAD v1

### Furiosa RNGD

2026-09-26 서버 실행에서 다음 조합을 확인했다.

| 항목 | 값 |
|---|---|
| target | `furiosa-rngd-torch` |
| 환경 | Torch 2.10.0+cpu, Furiosa Torch 2026.3.0, Transformers 4.57.6, NumPy 2.5.1 |

smoke에서는 strict 첫 호출, RNGD 출력, evaluator 연결과 ResultStore를 확인한다.
전체 SQuAD 품질이나 latency 분포는 별도로 측정한다. QA head는 pooler를 사용하지
않으므로 `bert.pooler.dense.*`의 `UNEXPECTED` load report는 비치명적 경고다.

같은 BERT graph는 Transformers 5.1.0 및 5.14.1 환경에서
`eager fallback is not allowed`와 `furiosa.UnsupportedOpError: failed to compile the graph`
로 strict compile에 실패했다. 이 실패는 데이터셋이나 RNGD 미인식이 아니라 package
조합별 graph/compiler 호환성 기록으로 보존한다.

### Rebellions CA22

최종 3-input artifact SHA-256은
`caada10a3e055df43b24ac388e8fccb5b71fc8fe4a1c08c51dca91922a600b33`이다.
smoke에서 `output[0]=start_logits`, `output[1]=end_logits`와 동일 answer span을
확인했다. 그러나 배포 경로의 `model.rbln.json` sidecar가 없던 실행이 있었고,
현재 evaluator는 question, special, padding 위치를 제외하는 persisted context mask를
사용하지 않는다. strict logit parity와 전체 task-level 평가는 미승인 상태다.
남은 evaluator 조건은
[Rebellions 트러블슈팅](../../docs/vendors/rebellions/rbln-troubleshooting.md)을 따른다.

### Mobilint ARIES

legacy artifact SHA-256은
`5d1ff5a263a15b49e62a4d14fdfbfd9e261a7b114f65a2541c6d0d3bf54d03a2`이다.
standalone 문자열 평가와 이전 framework의 token-coordinate 평가는 metric 정의가
다르므로 두 값을 직접 비교하지 않는다. 현재 `main.py` 실행은 새 CSV, run ID,
package snapshot을 모은 뒤 strict/current evidence로 승격한다.
legacy attempt와 metric 정의는
[Mobilint 컴파일 실험 기록](../../docs/vendors/mobilint/mobilint-compilation-experiments.md)을
따른다.

## 6. Llama 3.1 8B와 Llama 3.2 3B

### Furiosa RNGD

- Llama 3.1 8B는 Furiosa의 legacy artifact/repository 경로에서 SQuAD2 E2E와 native async를 실행한다.
- Llama 3.2 3B는 local weights와 custom FXB로 E2E/native async를 완료했다.
  다만 exact registry entry가 없어 nearest preset fallback을 사용했으므로
  `conditional`로 유지한다.

실행 중 문제 해결은 [Furiosa RNGD 트러블슈팅](../../docs/vendors/furiosa/furiosa-rngd-troubleshooting.md)을
따른다.

### Rebellions CA22

두 모델 모두 공식 8-NPU 구성이 아니라 한 장 CA22의
`unsupported_single_npu_experiment`다.

smoke에서는 엔진 실행과 async 회계, 종료 시 context 해제를 확인한다. 성능과 품질은 별도로 측정한다.

세부 artifact와 runtime 계약은
[Rebellions ATOM Llama vLLM 검증 보고서](../../docs/vendors/rebellions/rbln-vllm-atom-validation.md)를 따른다.

### Mobilint ARIES

두 모델의 동기 및 async 실행 명령과 artifact 준비 계약은
[Mobilint ARIES Transformer·LLM 실행 가이드](../../docs/vendors/mobilint/mobilint-aries-transformers.md)에
있다. 모델 해제와 NPU 메모리 반환까지 확인한다.
Llama 3.2 3B는 성공 실행 보고가 있으나 run ID, 전체 sample 수,
tokenizer/checkpoint hash와 결과 CSV가 아직 중앙 ledger에 묶이지 않았으므로
`evidence_pending`을 유지한다.

## 7. 공정한 비교를 위한 고정 계약

벤더마다 compiler, runtime ABI, 양자화와 host adapter가 다르므로 동일 binary나 동일
Python 환경을 요구하지 않는다. 대신 다음 의미 경계를 고정해야 한다.

1. 모델 repository와 revision, tokenizer, checkpoint hash를 고정한다.
2. 데이터셋 file hash, split, sample 수와 순서를 고정한다.
3. 입력 길이, batch size, warmup과 worker 수를 고정한다.
4. LLM은 prompt template, decoding, EOS/stop과 `max_new_tokens`를 고정한다.
5. 동일 evaluator와 metric 정의를 사용한다.
6. host 전처리·후처리와 CPU subgraph를 공개한다.
7. precision, quantization, NPU 수, tensor parallel과 sequence limit를 공개한다.
8. 성능 비교의 주 경계는 공통 `System E2E`로 두고, vendor runtime-call은 진단값으로
   분리한다.

예를 들어 Mobilint BERT는 host에서 embedding을 계산한 뒤 ARIES artifact에 전달할 수
있다. 이 host 구간이 runtime-call에 포함되지 않으면 다른 벤더의 runtime-call과 직접
비교하지 않는다. 반대로 System E2E에는 공통 runner가 관측한 데이터 준비, adapter,
runtime과 evaluator 경계가 모두 반영되어야 한다.

같은 서버에 세 NPU가 장착됐다는 사실은 host 조건 통제에 유리하지만, 서로 다른
artifact precision, NPU 수, offload 경계와 vendor runtime 차이를 제거하지는 않는다.
따라서 이 결과는 고정 workload에서의 vendor-native deployment 비교이지, 동일한
저수준 연산 조건의 순수 NPU-core 순위표가 아니다.

## 8. 전력 상태

전력 수집기는 구현 중이다. 공통 측정 경계가 검증되기 전까지 cross-NPU 표에는
`unavailable`을 사용하며 0 W 또는 추정값을 채우지 않는다. 최종 전력 기록에는 최소한
다음 항목이 필요하다.

- telemetry source와 측정 domain: chip, board/card 또는 system
- sample timestamp와 interval
- idle baseline과 안정화 구간
- measurement 시작·종료 경계
- 성공 sample 수와 monitor coverage
- 평균·최대 전력, energy J와 idle-subtracted energy
- System E2E sample 구간과의 정렬 방식

서로 다른 telemetry domain을 같은 `power_w` 열에 넣어 직접 비교하지 않는다.

## 9. 남은 증거 수집 순서

1. Llama 3.1 8B 세 벤더에서 같은 prompt·sample order·decoding과
   `max_new_tokens`로 비교용 run을 새로 수행한다.
2. Llama 3.1 8B 세 run의 artifact/tokenizer/checkpoint hash와 package snapshot을
   결과 bundle에 추가한다.
3. Mobilint Llama 3.2 3B의 run ID, artifact/tokenizer hash와 smoke/full 범위를 수집한다.
4. Furiosa 4.57.6 환경에서 TTM-R2 240-window full CSV를 새로 저장한다.
5. Furiosa BERT SQuAD v1을 전체 또는 사전 고정한 sample 수로 실행한다.
6. Mobilint BERT SQuAD 현재 `main.py` CSV, run ID, artifact hash와 package freeze를 묶는다.
7. Rebellions BERT sidecar를 복구하고 context-masked evaluator로 전체 품질을 재검증한다.
8. 공통 전력 collector의 domain과 System E2E 정렬을 검증한 뒤에만 전력 비교표를 연다.

새 결과는 비공개 기록에 보관한다. 기존 행을 덮어쓰지 않고 날짜, commit, 환경 snapshot과 run ID를 함께
추가한다. 실패 attempt도 삭제하지 않으며 성공한 후속 실행과 별도로 보존한다.
