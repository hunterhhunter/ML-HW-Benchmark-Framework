# AI Benchmark Framework

ONNX Runtime, TensorRT, vLLM과 벤더 NPU Runtime을 같은 실행 흐름에 연결하는 벤치마크 프레임워크입니다.
모델 프로필에 준비 스크립트가 있는 기본 경로에서는 누락된 모델·데이터를 준비할 수
있습니다. 벤더 SDK와 HEF·DXNN·MXQ·RBLN·FXB 같은 장치 artifact는 각 target의
조건에 맞게 준비해야 합니다. Runtime·Compiler·Monitor는 `target_id`로 조합합니다.

처음 실행한다면 [사용자 설명서](../docs/user-guide/README.md)의 환경·자산 준비, 소량 실행,
결과 확인 순서를 따른다.
구현 구조와 확장 절차는 [개발자 설명서](../docs/developer-guide/README.md)에 있다.
[전체 문서 안내](../docs/README.md)에서 벤더 운영 가이드와 검증 기록을 찾을 수 있다.

## 빠른 시작

```bash
# 환경 설정
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 기본 프로필 예시: 누락된 모델·데이터는 준비 스크립트가 실행될 수 있음
python src/main.py --model resnet50 --target cpu
python src/main.py --model yolov5m --target cpu
python src/main.py --model yolov8s-pose --target cpu --max-steps 1
python src/main.py --model bert-base-uncased --target cpu

# CUDA와 vLLM은 해당 장치·패키지·모델 접근 권한을 준비한 환경에서 실행
python src/main.py --model yolov8s-pose --target cuda --max-steps 1
python src/main.py --model llama-3.2-3b --target vllm-cuda

# 기존 backend/device 방식도 그대로 동작합니다.
python src/main.py --model resnet50 --backend onnxruntime --device cpu

# SDK 없이 NPU plugin 구조를 확인하는 mock target
python src/main.py --model resnet50 --target vendor_mock_npu --max-steps 1 --warmup 0 --monitor
```

자동 준비에는 네트워크나 모델 접근 권한이 필요할 수 있습니다. NPU 실행 전에는
[사용자 설치 안내](../docs/user-guide/01-installation.md)와
[조합별 설정](../docs/user-guide/02-configuration.md)을 확인하세요.
TTM-R2의 Furiosa/RBLN/ARIES 당시 검증 조건은 [TTM-R2 기록](docs/ttm-r2-framework.md)에 있습니다.

## 지원 모델

아래는 주요 실행 경로의 예시입니다. 모델 이름과 target의 모든 조합이 실행·검증된 것은
아니며, 실제 artifact의 입출력·전처리 조건은 모델별 명세를 따릅니다.

| 모델 이름 | 태스크 | 주요 실행 경로 | 데이터셋 |
|---|---|---|---|
| `resnet50` | 이미지 분류 | onnxruntime / `tensorrt` / `rbln-static` | ImageNet-1K |
| `yolov5m` | 객체 탐지 | onnxruntime / `tensorrt` / `rbln-static` | COCO128 |
| `yolov8s-pose` | 자세 추정 (OKS AP) | onnxruntime CPU/CUDA / `tensorrt` | COCO 2017 val |
| `bert-base-uncased` | 텍스트 분류 (SST-2) | onnxruntime / `mobilint-aries` / `rbln-static` | SST-2 numpy |
| `bert-base-uncased-squad-v1` | 질문 답변 (SQuAD) | onnxruntime / `mobilint-aries` / `rbln-static` | SQuAD numpy |
| `llama-3.1-8b` | 텍스트 생성 | vllm / `rbln-vllm` (ATOM 8장 공식, 1장 opt-in 용량 실험) | SQuAD 2.0 |
| `llama-3.2-3b` | 텍스트 생성 | vllm / onnxruntime / `rbln-vllm` / `mobilint-aries-llm` | SQuAD 2.0 |
| `ttm-r2` | 시계열 예측 | `furiosa-rngd-torch` / `rbln-static` / `mobilint-aries` | ETTh1 (`OT`, 240 windows) |

RBLN static은 이미지 분류, 객체 탐지, BERT 언어 이해
(분류·QA), 시계열 예측의 네 가지 task family를 지원한다. Llama
generation은 `rbln-static`이 아니라 내부 vLLM RBLN 엔진을 사용하는
`rbln-vllm` target으로 실행한다. Llama 모델 준비, 한 장 3B 및 8B opt-in
실험, 8장 공식 구성, sync/async 명령과 cleanup 절차는
[RBLN vLLM 실행 가이드](../docs/vendors/rebellions/rbln-vllm-setup.md)를 참고한다. 정적 모델은
[RBLN-CA22 운영 가이드](../docs/vendors/rebellions/rbln-setup.md)를 참고한다. 일곱 모델의
provenance, exact compile command, inspect, SHA256과 artifact handoff 절차는
[RBLN 컴파일 재현 가이드](../docs/vendors/rebellions/rbln-compilation.md)를 기준으로 한다.
TTM-R2의 세 NPU 공통 `main.py` 당시 실행 명령, 자산 해시와 최종 합격 기준은
[TTM-R2 3종 NPU 검증 기록](docs/ttm-r2-framework.md)을 참고한다.
에지 4종 NPU의 artifact·전처리·확인된 조합과 재현 명령은
[ResNet50](docs/model-execution-specs/resnet50.md),
[YOLOv5m](docs/model-execution-specs/yolov5m.md),
[YOLOv8s-pose](docs/model-execution-specs/yolov8s-pose.md) 실행 명세에 정리했다.
세 모델의 Regulus 실행에는 직접 컴파일한 모델 MXQ를 사용한다.

## CLI 옵션

```
python src/main.py --model <name> [options]

필수:
  --model           모델 프로필 이름 (위 표 참조)

선택 (생략 시 프로필 기본값 사용):
  --target          실행 target_id. 지정 시 backend/device보다 우선
  --onnx            ONNX 모델 파일 경로
  --hef             HailoRT 실행용 HEF 파일 경로
  --artifact        target 전용 사전 컴파일 artifact 경로 (예: Mobilint .mxq, DEEPX .dxnn, Rebellions .rbln)
  --mobilint-bert-weights
                    Mobilint embedding-input BERT MXQ용 weight_dict.pth 경로
  --image-preprocess-profile
                    Mobilint raw vision artifact profile (기본: auto)
  --fxb             Furiosa RNGD의 선택적 FXB override 경로
  --model-path      HuggingFace repository ID 또는 모델 디렉터리 (`rbln-vllm`은 준비된 로컬 디렉터리 필수)
  --dataset         데이터셋 경로
  --backend         레거시 Runtime 직접 선택. 현재 선택지는 --help 참조 (기본: onnxruntime)
                    iree는 등록된 placeholder이며 실행 불가; NPU는 --target 권장
  --device          cpu | cuda (기본: cpu)
  --compile         target에 compiler가 있으면 컴파일 수행 (기본)
  --no-compile      target compiler를 건너뛰고 원본 artifact 전달
  --compile-option  벤더 compiler 옵션 key=value. 여러 번 지정 가능
  --runtime-option  런타임 옵션 key=value. 여러 번 지정 가능
  --batch-size, -b  배치 크기 (기본: 1)
  --warmup, -w      웜업 횟수 (기본: 2)
  --max-new-tokens  LLM 최대 생성 토큰 수 (기본: 256)
  --max-model-len   vLLM KV 캐시 최대 컨텍스트 길이
  --inference-mode  e2e | async_queue (기본: e2e)
  --results-path    결과 CSV 경로 (기본: results/benchmark_results.csv)
  --debug           샘플별 예측/정답 로그 출력
```

## 비동기 추론 큐

결과의 시간 경계와 지표 해석은 [측정 계약](docs/measurement-contract.md)을 먼저
확인하세요. 비동기 timestamp와 trace의 상세 정의는 아래 측정 가이드에 있습니다.

기존 순차 실행인 `e2e`가 기본값이며 그대로 사용할 수 있습니다.

```bash
python src/main.py --model resnet50 --target cpu --inference-mode e2e
```

Offline형 비동기 큐는 가능한 한 빠르게 요청을 공급합니다. async에서
`--batch-size`는 동적으로 묶을 최대 batch size입니다.

```bash
python src/main.py \
  --model resnet50 \
  --target cpu \
  --inference-mode async_queue \
  --scenario offline \
  --batch-size 1 \
  --queue-capacity 256 \
  --worker-count 1 \
  --batch-timeout-ms 1
```

정확도 패스를 건너뛰고 Runtime-call 완료 처리량만 측정하려면
`--async-pass runtime-only`를 추가합니다. 이 실행의 `quality_status`는
`skipped`, `comparison_eligible`은 `False`이며 정확도 수치는 생성되지 않습니다.

```bash
python src/main.py --model resnet50 --target cpu \
  --inference-mode async_queue --scenario offline \
  --async-pass runtime-only --max-samples 100 --min-samples 100
```

독립 요청을 동적으로 묶으려면 모델과 runtime이 dynamic batch를 지원하고,
dataloader/pipeline metadata의 `is_static_batched`가 `False`여야 합니다.
`is_static_batched=True`인 loader는 이미 batch된 단일 request 경로를 사용하므로
`--batch-size`가 1보다 커도 요청을 합치지 않으며 관측 batch가 1일 수 있습니다.

Server-like 부하는 seed 기반 요청 간격으로 target QPS를 재현합니다.

```bash
python src/main.py \
  --model resnet50 \
  --target cpu \
  --inference-mode async_queue \
  --scenario server_like \
  --target-qps 100 \
  --min-duration-sec 10 \
  --min-samples 100
```

`async_queue` 결과는 MLPerf 결과가 아닙니다. MLPerf LoadGen은 신뢰성 설계의
레퍼런스로만 사용했으며, `async_queue` 모듈과 실행 경로는 LoadGen을 import하거나
사용하지 않고 SUT/QSL API, 공식 validity 규칙, 로그 호환,
submission·compliance·audit를 구현하지 않습니다. 기존
`src/adapters/loadgen_adapter.py`는 이 경로와 분리된 비활성 legacy skeleton이며
이번 구현의 통합 대상이 아닙니다.

지표 경계, 결과 파일, 유효성 판정, e2e 대비 기대 효과와 위험은
[비동기 추론 큐 측정 가이드](docs/async-inference-queue.md)를 참고하세요.

## 기본 Target

`target_id`는 runtime, compiler, monitor, artifact format, device selector, capability를 묶는 실행 단위입니다. CLI에서는 `--target`이 우선이며, 기존 `--backend/--device` 입력은 아래 target으로 매핑되어 하위 호환됩니다.

| target_id | Runtime | Compiler | Monitor | Artifact | 용도 |
|---|---|---|---|---|---|
| `cpu` | `onnxruntime` | - | `system` | `onnx` | CPU baseline |
| `cuda` | `onnxruntime` | - | `nvidia`, `system` | `onnx` | NVIDIA GPU ONNX 실행 |
| `tensorrt` | `tensorrt` | `tensorrt` | `nvidia`, `system` | `plan` | [TensorRT 엔진 빌드 및 재사용](../docs/vendors/nvidia/tensorrt-native-runtime.md) |
| `vllm-cpu` | `vllm` | - | `system` | `hf_model` | CPU vLLM 생성, CPU용 vLLM backend 필요 |
| `vllm-cuda` | `vllm` | - | `nvidia`, `system` | `hf_model` | NVIDIA GPU vLLM 생성 |
| `furiosa-rngd` | `furiosa_llm` | - | `system` | `fxb` | Furiosa RNGD LLM 생성 |
| `furiosa-rngd-torch` | `furiosa_torch` | - | `system` | `pytorch_model` | Furiosa RNGD 검증 모델(BERT, TTM-R2) strict compile |
| `vendor_mock_npu` | `mock_npu` | `mock_npu` | `mock_npu`, `system` | `mockbin` | SDK 없는 NPU plugin 검증 |
| `hailo8` | `hailort` | - | `ina3221`, `hailo`, `system` | `hef` | Hailo-8/8L HEF sync/native async |
| `hailo10h` | `hailort` | - | `ina3221`, `hailo`, `system` | `hef` | Hailo-10H HEF sync/native async |
| `deepx` | `deepx` | `deepx` | `ina3221`, `deepx`, `system` | `dxnn` | DEEPX DX-COM compile + DX-RT sync/native-async inference |
| `mobilint-aries` | `mobilint` | - | `mobilint`, `system` | `mxq` | ARIES용 precompiled MXQ sync/native-async inference |
| `mobilint-regulus` | `mobilint` | - | `mobilint`, `system` | `mxq` | REGULUS용 precompiled MXQ sync/native async, bundle 0·Cluster0/Core0 NPU-only 검증 |
| `mobilint-aries-llm` | `mobilint_llm` | - | `mobilint`, `system` | `hf_model` | ARIES용 준비된 Model Zoo LLM 생성 |
| `rbln-static` | `rbln` | - | `rbln`, `system` | `rbln` | Rebellions CA22 precompiled static sync/native async |
| `rbln-vllm` | `rbln_vllm` | - | `rbln`, `system` | `rbln_llm_dir` | Rebellions CA22 prepared Llama directory sync/native async generation |

`vendor_mock_npu`는 실제 성능 측정용이 아니라 registry/lazy import, compiler artifact cache, monitor metric 저장 흐름을 검증하기 위한 기준 plugin입니다.

`vllm-cpu`는 일반 CUDA용 vLLM wheel에서 `device=cpu`로 전환되는 target이 아닙니다. vLLM이 CPU backend로 감지되는 build/wheel이 설치되어 있어야 하며, 그렇지 않으면 `vllm-cuda` 또는 ONNX Runtime CPU target을 사용하세요.

Hailo target은 HailoRT Python wheel과 Ubuntu package가 설치된 환경에서 `.hef` 파일을 직접 실행합니다. Hailo-8/8L은 `hailo8`, Hailo-10H는 `hailo10h` target을 사용하면 결과 CSV의 `target_id`와 `accelerator_name`이 분리되어 저장됩니다.
전력 측정이 보드/펌웨어에서 지원되지 않으면 Hailo collector는 온도만 수집하고 `hw_accel_monitor_note`에 fallback 사유를 남깁니다.
Jetson 시스템 입력단 전력의 별도 수집 절차는 [INA3221 가이드](docs/edge-ina3221-power.md)를 따릅니다.

```bash
python src/main.py --model resnet50 --target hailo8 --hef /path/to/resnet50.hef --layout NHWC --monitor
python src/main.py --model resnet50 --target hailo10h --hef /path/to/resnet50_10h.hef --layout NHWC --monitor
```

Furiosa RNGD Llama는 Furiosa-LLM 2026.3.0 환경에서, BERT SST-2/SQuAD는 PyTorch 2.10.0 기반 Furiosa Torch 2026.3.0 환경에서 실행합니다. 두 환경은 분리해야 합니다. Llama의 `--model-path`에는 Furiosa 모델 repository ID 또는 로컬 repository 디렉터리를 전달하고, BERT에는 검증된 로컬 Hugging Face 모델 디렉터리를 전달합니다. 설치, 서버 없는 E2E/async 실행, 장비 검증 절차는 [Furiosa 가이드](../docs/vendors/furiosa/furiosa-rngd-setup.md)를 참조하세요.

DEEPX target은 DX-COM의 `dxcom` CLI로 ONNX와 config JSON을 `.dxnn`으로 컴파일한 뒤 `dx_engine` Python package가 설치된 DX-RT 환경에서 실행합니다. `e2e`는 동기 `run()` 경로를 유지하고, `async_queue`는 warmup부터 측정까지 DX-RT callback 기반 `run_async()` 경로를 사용합니다.
DX-COM wheel은 별도로 설치해야 하며, `dxcom --version`으로 CLI가 PATH에 있는지 확인하세요.
`--monitor`를 켜면 DX-RT `DeviceStatus` API로 NPU 온도, 전압, 클럭과 CPU/RAM 지표를 함께 수집합니다.
Jetson checkout, DX-RT 3.3.2 사전 확인, ResNet50/YOLOv5M E2E·async 전체 명령과 합격 기준은 [DEEPX 가이드](../docs/vendors/deepx/deepx-setup.md)를 참조하세요.

```bash
python src/main.py --model resnet50 --target deepx \
  --compile-option config_path=/path/to/resnet50_config.json \
  --layout NCHW --monitor
```

이미 컴파일된 `.dxnn` artifact를 실행할 때는 compile 단계를 건너뜁니다. 런타임 옵션으로 `device_ids=0,1`, `bound_option=NPU_ALL`, `use_ort=true`, `buffer_count=8`, `input_layout=NHWC`, `batch_mode=microbatch` 등을 지정할 수 있습니다.

```bash
python src/main.py --model resnet50 --target deepx --no-compile \
  --artifact /path/to/resnet50.dxnn --layout NCHW --monitor
```

사전컴파일 ResNet50 native async 빠른 검증 예시입니다. DX-RT native async는
job당 sample 하나만 지원하므로 `--batch-size 1`을 사용합니다.

```bash
python src/main.py --model resnet50 --target deepx --no-compile \
  --artifact models/deepx/ResNet50.dxnn \
  --dataset datasets/imagenet_1k \
  --inference-mode async_queue --scenario offline \
  --batch-size 1 --worker-count 4 --queue-capacity 16 \
  --min-samples 8 --max-samples 8 --warmup 2 \
  --runtime-option device_ids=0 \
  --runtime-option bound_option=NPU_ALL \
  --runtime-option buffer_count=6 \
  --save-request-trace \
  --results-path results/deepx_device_validation.csv
```

## Mobilint BERT embedding MXQ

ARIES용 SST-2와 SQuAD v1 MXQ는 token ID가 아니라 `float32 [1,L,768]`
`embeddings` 하나를 입력으로 받는다. 기존 BERT loader가 읽은 token 배열은 runtime
호출 전에 `--mobilint-bert-weights`의 embedding table과 LayerNorm을 사용해 변환된다.
따라서 보고되는 runtime latency에는 qb Runtime inference와 출력 정규화가 포함되지만
CPU embedding 생성 시간은 포함되지 않는다. 두 artifact는 batch 1, `single` Core0,
동기 E2E부터 검증한다.

```bash
python src/main.py \
  --model bert-base-uncased \
  --target mobilint-aries \
  --artifact /path/to/sst2.mxq \
  --mobilint-bert-weights /path/to/sst2/weight_dict.pth \
  --dataset datasets/sst2_numpy \
  --inference-mode e2e --batch-size 1 --warmup 2 --max-steps 64 \
  --runtime-option core_mode=single --no-compile

python src/main.py \
  --model bert-base-uncased-squad-v1 \
  --target mobilint-aries \
  --artifact /path/to/squad1.mxq \
  --mobilint-bert-weights /path/to/squad1/weight_dict.pth \
  --dataset datasets/squad_numpy \
  --inference-mode e2e --batch-size 1 --warmup 2 --max-steps 64 \
  --runtime-option core_mode=single --no-compile
```

SQuAD SDK 출력 순서는 `end_logits`, `start_logits`로 고정하며 결과 CSV의
`mobilint_output_order`에도 같은 순서를 기록한다. 설치 확인, 실제 서버 artifact 경로,
MXQ 검사 및 합격 기준은
[Mobilint ARIES Transformer·LLM 실행 가이드](../docs/vendors/mobilint/mobilint-aries-transformers.md)를
참고한다. 이 경로는 `mobilint-aries-llm`이나 vision loader를 사용하지 않는다.

## Mobilint vision MXQ

Regulus 실행은 `mobilint-regulus`를 사용한다. adapter는 내부적으로 qbruntime을
호출하고, `mbltml`이 설치된 경우에는 이를 우선 사용하며 Regulus Yocto에서는
`/dev/regulus-npu0` kernel node를 확인한다. `force_single_npu_bundle(0)` 및 launch
후 `Cluster0/Core0` 검증이 완료된 경우에만 CSV와 async 상세에
`runtime_version`, `npu_only_verified=True`, `execution_binding`을 기록한다.
`infer_speedrun()`은 E2E 측정에 사용하지 않는다. 실제 보드 실행 명령과 결과
해석은 [Mobilint Regulus qb Runtime 실행 가이드](../docs/vendors/mobilint/mobilint-regulus-runtime.md)를
따른다.

공유 raw vision 경로는 official basename 두 개를 profile로 등록합니다.

| profile ID | official basename | task | input | outputs | 기본 threshold | ARIES/REGULUS 공유 |
|---|---|---|---|---|---|---|
| `mobilint-resnet50-imagenet1k-v2` | `resnet50_IMAGENET1K_V2.mxq` | 이미지 분류 | `(1,224,224,3)` `uint8` NHWC | profile 미고정; SDK metadata 사용 | - | 예 |
| `mobilint-yolov5m-default` | `yolov5m.mxq` | COCO 객체 탐지 | `(1,640,640,3)` `uint8` NHWC | raw heads `(1,20,20,255)`, `(1,40,40,255)`, `(1,80,80,255)` | confidence `0.001`, IoU `0.65`, max detections `300` | 예 |

`auto`는 model, task, exact basename이 모두 일치해야 합니다. 알 수 없는 artifact는 generic
전처리로 fallback하지 않습니다. Model Zoo는 parity 확인에만 사용하며 production에서
import하지 않습니다. qb Runtime SDK metadata가 profile 계약과 일치해야 하고, compiler
연동/MXQ 자동 컴파일과 YOLOv5mu, P6, segmentation, OBB는 범위 밖입니다.

Regulus VG-E2E YOLOv8s-pose는 직접 컴파일한 모델 MXQ와 별도
`regulus-vg-e2e-yolov8s-pose-raw-v1` 프로필을 명시해야 합니다. `model.mxq`
파일명만으로 선택하지 않으며 Aries에는
적용되지 않습니다. 입력은 raw RGB `uint8` NHWC 640×640, 출력은 stride
8/16/32마다 keypoint 51·DFL 64·class 1채널의 9개 head입니다. E2E는
디코더와 COCO Pose evaluator를 통해 OKS AP를 측정합니다. 아래는 동일한
MXQ·COCO val2017·전처리 프로필을 쓰는 동기 `e2e`와 `async_queue`
품질·런타임 패스 명령입니다.

```bash
python src/main.py --model yolov8s-pose --target mobilint-regulus \
  --artifact /path/to/pose/model.mxq --dataset /path/to/coco \
  --image-dir /path/to/coco/images/val2017 \
  --label-dir /path/to/coco/annotations/person_keypoints_val2017.json \
  --image-preprocess-profile regulus-vg-e2e-yolov8s-pose-raw-v1 \
  --no-compile --inference-mode e2e --batch-size 1 --warmup 10 --max-steps 5000

python src/main.py --model yolov8s-pose --target mobilint-regulus \
  --artifact /path/to/pose/model.mxq --dataset /path/to/coco \
  --image-dir /path/to/coco/images/val2017 \
  --label-dir /path/to/coco/annotations/person_keypoints_val2017.json \
  --image-preprocess-profile regulus-vg-e2e-yolov8s-pose-raw-v1 \
  --no-compile --inference-mode async_queue --scenario offline \
  --async-pass quality-and-runtime --batch-size 1 --worker-count 4 \
  --queue-capacity 256 --warmup 10 --max-samples 5000 --min-samples 5000
```

`quality-and-runtime`은 품질 평가와 Runtime-call 측정을 나누어 기록합니다.
처리량은 `async_runtime_completed_samples_per_sec`(Runtime-call 반환 기준)로
보고하며 순수 NPU 코어 처리량으로 해석하지 않습니다.
정적 단일 NumPy 입력을 사용하는 async 실행에는 `--async-preload-inputs`를
추가할 수 있습니다. 선택된 샘플의 전처리를 측정 전에 mmap에 끝내며 E2E에서는
사용할 수 없습니다. 사전 적재 시간은 처리량에서 제외되지만 mmap page fault와
입력 공급 부하는 남을 수 있습니다. details sidecar의 `run.async_preload_*`
필드로 사용 여부와 텐서 계약을 확인하세요.

다음 smoke command는 저장소 루트에서 실행하며 실제 ARIES2 성공 여부는 hardware 로그로
별도 확인해야 합니다.

```bash
python framework/src/main.py \
  --model resnet50 \
  --target mobilint-aries \
  --artifact framework/models/mobilint/resnet50/aries/resnet50_IMAGENET1K_V2.mxq \
  --dataset framework/datasets/imagenet_1k \
  --image-preprocess-profile auto \
  --layout NHWC \
  --no-compile \
  --warmup 2 \
  --max-steps 10 \
  --monitor

python framework/src/main.py \
  --model yolov5m \
  --target mobilint-aries \
  --artifact framework/models/mobilint/yolov5m/aries/yolov5m.mxq \
  --dataset /path/to/coco \
  --image-preprocess-profile auto \
  --layout NHWC \
  --no-compile \
  --runtime-option core_mode=global8 \
  --runtime-option conf_threshold=0.001 \
  --runtime-option iou_threshold=0.65 \
  --monitor \
  --inference-mode async_queue \
  --scenario offline \
  --queue-capacity 16 \
  --worker-count 1 \
  --max-samples 10
```

Sync, monitor, native-async 인수 명령과 반환할 SDK/driver version, artifact hash,
Model Zoo 비교, telemetry 및 shutdown count 목록은
[runtimes guide](src/runtimes/README.md#aries2-vision-인수-명령)를 참고하세요.

## Rebellions RBLN static

RBLN target은 device 0 `RBLN-CA22`용으로 미리 compile된 fixed-shape
`.rbln`을 실행한다. Raw Hugging Face directory나 ONNX file을 runtime에서
자동 compile하지 않으며, single NPU와 request batch 1만 보장한다.
Offline artifact 생성과 검증은
[RBLN 컴파일 재현 가이드](../docs/vendors/rebellions/rbln-compilation.md)의 repository recipe를
사용한다.
SDK inspect가 BERT SQuAD의 두 output name을 생략하는 경우에는 artifact와 함께
SHA256으로 결합된 `model.rbln.json` output manifest가 필요하다. SQuAD artifact는
`input_ids`, `attention_mask`, `token_type_ids` 세 입력을 모두 `int64 (1,384)`로
compile해야 한다.

```bash
python3 -m src.main --model resnet50 --target rbln-static \
  --artifact models/rbln/resnet50/model.rbln \
  --dataset datasets/imagenet_1k --batch-size 1 --monitor
```

## 아키텍처

```
src/main.py (CLI 오케스트레이터)
      |
      v
Target Registry (src/core/targets.py)
      |
      +-- Runtime Registry   (src/runtimes/)
      +-- Compiler Registry  (src/compilers/)
      +-- Monitor Registry   (src/monitors/)
      |
      v
Loader / Runtime / Decoder / Evaluator / Monitor 조립
      |
      +-- e2e: BenchmarkRunner → InferenceEngine.run_e2e()
      +-- async_queue: InferenceEngine.run_async()
      |
      v
ResultStore (CSV / async details / 선택적 trace)
```

Runtime·Compiler·Monitor·Target은 registry로 선택합니다. Loader·Decoder·Evaluator는
현재 factory 분기로 선택하며, 모델별 입력·출력 계약에 따라 `main.py`의 조립
옵션도 달라집니다. 구현 순서와 수정 위치는
[전체 구조](../docs/developer-guide/01-architecture.md)와
[모델·태스크 확장](../docs/developer-guide/03-model-and-task-extension.md),
[NPU 확장](../docs/developer-guide/04-npu-adapter-extension.md)을 따릅니다.

## Compile-aware 실행 흐름

target에 `compiler_name`이 있고 `--compile`을 사용하면 compile 단계를 실행합니다.

1. CLI/API 요청에서 `target_id`를 해석합니다.
2. 컴파일 경로는 `artifacts/<target_id>/`를 출력 위치로 전달합니다. 캐시 판단과 재사용 조건은 compiler 구현이 담당합니다.
3. compiler는 artifact 경로 또는 `CompileResult`를 반환하고, 호출자가 이를 정규화합니다.
4. Runtime은 선택된 artifact를 `CompiledModel` 인터페이스로 받습니다. `--no-compile`인 native target에는 맞는 형식의 사전 준비 artifact가 필요합니다.
5. 결과 CSV에는 `target_id`, `accelerator_vendor`, `accelerator_name`, `runtime_name`, `compiler_name`, `artifact_format`이 함께 저장됩니다.

현재 plugin 확장 절차는 [개발자 NPU 확장 장](../docs/developer-guide/04-npu-adapter-extension.md)을,
등록 예제와 구현 범위는 [개발자 NPU 어댑터 확장 가이드](../docs/developer-guide/04-npu-adapter-extension.md)를 참조하세요.

## 모델/데이터셋 준비

프로필에 데이터 준비 스크립트가 있으면 누락된 데이터를 준비할 수 있습니다.
모델 자동 준비는 target과 artifact 형식에 따라 생략됩니다. 벤더 장치 artifact,
SDK·driver와 준비된 LLM 디렉터리는 이 절차로 모두 생성되지 않습니다.
모델·데이터 바이너리는 Git에 포함되지 않으며, 사용자 지정 경로는 자동 준비
대상이 아닙니다. 기본 데이터 경로가 이미 있어도 내용이 불완전하면 다시 준비합니다.
스크립트를 수동으로 실행하려면:

```bash
# 모델 다운로드
python models/prepare_resnet50_kalray.py
python models/prepare_yolov5m.py
python models/prepare_yolov8_vision.py
python models/prepare_bert_sst2.py
python models/prepare_bert_squad.py
python models/prepare_llama_3_2_3b.py  # Hugging Face 토큰 필요
python models/prepare_patchtst.py
python models/prepare_ttm_r2.py

# 데이터셋 다운로드
python datasets/prepare_imagenet_1k.py
python datasets/prepare_coco128.py
python datasets/prepare_coco_vision.py
python datasets/prepare_text_numpy.py  # BERT 텍스트 분류용
python datasets/prepare_squad_numpy.py # BERT QA용; token_type_ids 포함
python datasets/prepare_squad2.py      # Llama용
python datasets/prepare_etth1.py       # PatchTST/TTM-R2용
```

YOLOv8s-pose smoke 검증은 실제 COCO 이미지 한 배치만 처리합니다.
`--max-steps`를 생략하면 COCO val2017 전체에 대해 OKS AP를 계산합니다.

```bash
# CPU/CUDA smoke (실제 ONNX + 실제 COCO 입력)
python src/main.py --model yolov8s-pose --target cpu --max-steps 1 --warmup 1
python src/main.py --model yolov8s-pose --target cuda --max-steps 1 --warmup 1

# 전체 COCO 평가
python src/main.py --model yolov8s-pose --target cuda
```

## 테스트

```bash
# 전체 테스트
python -m pytest tests/ -v

# 단위 테스트만 (모델 파일 불필요)
python -m pytest tests/test_factory_api.py tests/test_bert_qa_loader.py tests/test_plugin_registry.py -v

# target registry / result metadata
python -m pytest tests/test_plugin_registry.py tests/test_result_store.py -q

# 전체 ONNX 벤치마크 일괄 실행
python tests/run_all_onnx_benchmarks.py
```
