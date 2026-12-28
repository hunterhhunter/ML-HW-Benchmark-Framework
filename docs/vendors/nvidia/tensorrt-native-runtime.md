# NVIDIA TensorRT 네이티브 런타임

NVIDIA GPU에서 `--target tensorrt`는 TensorRT 엔진을 직접 실행한다.
`--target cuda`는 기존대로 ONNX Runtime의 CUDA 실행 경로를 사용한다.
TensorRT 타깃은 프레임워크의 데이터 로더, 디코더, 평가기를 사용한다.
DeepStream 파이프라인 실행과 INT8 양자화·보정은 이 타깃의 범위에서 제외한다.

## 실행 준비

[프레임워크 환경](../../user-guide/01-installation.md)을 준비한 뒤 실행할 GPU와
호환되는 TensorRT 10 이상 Python 바인딩(`tensorrt`)과 `cuda-bindings`를
같은 Python 환경에 설치한다. `cuda-bindings`는 `framework/requirements.txt`에
포함되어 있다. TensorRT SDK는 이 타깃을 빌드하거나 실행할 때만 불러온다.

```bash
python -c 'import tensorrt as trt; from cuda.bindings import runtime; print(trt.__version__)'
```

아래 세 비전 모델의 기본 입력은 NCHW 형식의 FP32 텐서다. B는 실제 배치 크기다.
입력 자료형과 출력 모양은 모델 프로필 및 엔진과 일치해야 한다.

| 모델 프로필 | 입력 모양 | 출력 모양 | 데이터셋 |
|---|---|---|---|
| `resnet50` | B × 3 × 224 × 224 | B × 1,000 | ImageNet-1K |
| `yolov5m` | B × 3 × 640 × 640 | B × 25,200 × 85 | COCO128 |
| `yolov8s-pose` | B × 3 × 640 × 640 | B × 56 × 8,400 | COCO 2017 val |

엔진의 입출력은 GPU 메모리에 선형으로 배치해야 한다. 런타임은 최적화 프로필
0번을 사용하며 배치 축만 변경할 수 있다. 컴파일할 때 다른 동적 축은 모델
프로필의 크기로 고정한다. 형상 텐서나 실행 전에 크기를 확정할 수 없는 출력은 지원하지 않는다.

## ONNX로 엔진 빌드

저장소 루트에서 `framework`로 이동한 뒤 같은 셸에서 예시를 순서대로 실행한다.
파일과 데이터셋 경로는 실제 경로로 바꾼다. 첫 예시는 배치 축이 동적인 ResNet50을
배치 1~16으로 빌드하고, 배치 4로 한 배치를 예열한 뒤 두 배치를 측정한다.

```bash
cd framework
ONNX=/path/to/resnet50-dynamic.onnx
DATASET=/path/to/imagenet_1k

python src/main.py --target tensorrt --model resnet50 \
  --onnx "$ONNX" --dataset "$DATASET" --runtime-option device_id=0 \
  --batch-size 4 --warmup 1 --max-steps 2 \
  --compile-option min_batch=1 --compile-option opt_batch=4 --compile-option max_batch=16
```

- `device_id`는 빌드와 실행에 사용할 CUDA 장치 번호다. 기본값은 0이다. 컴파일 옵션에도 지정하면 두 값이 같아야 한다.
- `--monitor`를 켜면 NVIDIA 수집기는 CUDA 장치의 PCI 버스 ID로 NVML에서 같은 GPU를 찾는다. GPU 전력은 장치 전체의 측정값이다.
- `min_batch` 기본값은 1이고 `opt_batch`와 `max_batch`는 기본적으로 `--batch-size`를 따른다. 고정 배치 ONNX는 세 값과 실행 배치를 모두 해당 크기로 맞춘다.
- 마지막 배치도 엔진이 허용하는 범위에 들어야 한다. 5,000장을 배치 16으로 처리하면 마지막에 8장이 남으므로 배치 16 전용 엔진에서는 오류가 발생한다. 이때는 배치 8과 16을 모두 허용하는 프로필이 필요하다.

## 같은 엔진으로 반복 측정

빌드할 때마다 `artifacts/tensorrt/`에 새 `.plan` 파일이 생긴다. 같은 ONNX와
옵션으로 다시 빌드해도 출력 수치와 성능이 달라질 수 있다. 반복 측정에는 첫 실행의
`[Compiler]` 로그에 표시된 파일을 그대로 사용한다. 출처를 신뢰할 수 있고 실행 환경과
호환되는 `.plan` 또는 `.engine`만 로드한다. 실행 로그의 `plan_sha256` 값이
회차마다 같은지 확인하면 같은 엔진을 사용했는지 검증할 수 있다.

```bash
PLAN=artifacts/tensorrt/실제파일명.plan

python src/main.py --target tensorrt --model resnet50 \
  --no-compile --artifact "$PLAN" --onnx "$ONNX" --dataset "$DATASET" \
  --batch-size 16 --warmup 1 --max-steps 2
```

`--no-compile`에서는 `--compile-option`을 생략한다. `--onnx`를 함께 지정하면
입출력 이름을 읽고 ResNet50의 경우 ONNX 옆 `preprocessor_config.json`에서
정규화 설정도 읽는다. 엔진만 지정하면 단일 입출력 이름을 자동으로 연결하며
ResNet50은 기본 정규화 설정을 사용한다.

## 비동기 큐와 측정 범위

```bash
python src/main.py --target tensorrt --model resnet50 \
  --no-compile --artifact "$PLAN" --onnx "$ONNX" --dataset "$DATASET" \
  --inference-mode async_queue --worker-count 1 --batch-size 4 \
  --batch-timeout-ms 10 --warmup 1 --max-samples 50 --min-samples 1
```

`async_queue`는 프레임워크의 워커 한 개가 요청을 모아 같은 실행 컨텍스트를 사용한다.
배치가 최대 크기까지 차기 전에 제출될 수 있어 최소 배치 1이 필요하다.
TensorRT 타깃은 여러 요청을 콜백으로 완료하는 네이티브 비동기 실행을 지원하지 않는다.

비전 입력은 기본적으로 전처리 텐서 캐시를 사용하지 않고 원본 이미지에서 준비한다.
Runtime-call은 `run()` 진입부터 NumPy 출력 반환까지다. 입력 검사, 버퍼 준비,
호스트와 GPU 간 전송, 엔진 실행 및 스트림 동기화가 포함된다. 이미지 읽기와
전처리, 디코딩 및 평가는 이 구간 밖에서 수행한다.

## 웹에서 실행

실행 화면에서 타깃을 **NVIDIA TensorRT Native**로 선택한다.
새 엔진을 만들 때는 ONNX 경로를 지정한다. 기존 엔진을 실행할 때는
**컴파일 artifact 경로**에 엔진을 지정하고 **기본·고급 실행 옵션**에서
컴파일을 끈다. **설정 검토**에서 실행 명령과 파일 경로를 확인한다.
실제 엔진 호환성과 배치 범위는 실행 호스트에서 검사한다.
