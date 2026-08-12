# Regulus 정확도 검증 기록

이 문서는 Regulus RA에서 수행한 compiler/runtime 정확도 검증의 기록이다. 현재
framework에서 MXQ를 실행하는 canonical target은 `regulus`가 아니라
[`mobilint-regulus`](mobilint-regulus-runtime.md)이며, runtime 이름은 `mobilint`
(내부 qbruntime)이다. 현재 실행·NPU-only 증적 절차는 해당 가이드를 우선한다.

## NPU-only 및 E2E 조건

측정 전 다음 조건을 모두 확인한다.

- `get_available_device_numbers()`의 device 0 및 Regulus kernel node 확인
- `ModelConfig.set_single_core_mode()`의 Cluster0/Core0 설정 성공
- `ModelConfig.force_single_npu_bundle(0)` 성공 및 getter 값 0
- `Model.launch()` 뒤 target core가 정확히 Cluster0/Core0
- MXQ와 입력의 shape, dtype, layout 일치
- 컴파일 manifest의 `cpu_offload=false`

측정은 실제 입력 전달과 출력 회수를 포함하는 `Model.infer()`를 사용한다.
전송을 생략하는 `infer_speedrun()`은 사용하지 않는다. current main CSV에는 다음
근거가 저장된다.

```text
runtime_name=mobilint
runtime_version=v1.2.0
npu_only_verified=True
execution_binding=npu_bundle=0; core=Cluster0/Core0
```

current main의 공식 Regulus 비교는 동기 E2E만 사용한다. native async는 SDK output
buffer 재사용에 대한 slot lifetime 보강(PR #50)과 실기기 재검증 뒤에 별도 승인한다.

## Mobilint Model Zoo의 Ultralytics 모델 고정

비교 대상은 Mobilint가 배포한 Ultralytics 계열 ONNX를 리비전과 SHA-256으로
고정한다. 이름만 같은 다른 YOLO export로 바꾸지 않는다.

| 모델 | Mobilint 저장소 | 고정 리비전 | ONNX SHA-256 |
| --- | --- | --- | --- |
| YOLOv5m | `mobilint/YOLOv5m` | `4545117add8fb3bea343d944e3f6e91ee0b4910c` | `91500bbd772dd51d1cf1f36eefdf70ca4901991a65859070b99f2b07932bec19` |
| YOLOv8s-pose | `mobilint/YOLOv8s-pose` | `8d63aa2377c0cd180af965bd635e73ff0021af99` | `1c307373041c0a876c87c34b9e647ae39c81a5a9475b833cea8fecd6402eca8e` |

두 저장소에서 배포하는 MXQ는 `aries/` 아래에만 있다. Regulus용 공식 MXQ는
없으므로 Aries용 MXQ와 Model Zoo의 공개 정확도를 Regulus 측정 결과로 사용하지 않는다.

원본은 다음처럼 정확히 내려받고 검증할 수 있다.

```bash
cd framework
mkdir -p models/mobilint_model_zoo/yolov5m \
  models/mobilint_model_zoo/yolov8s-pose

curl -L \
  https://huggingface.co/mobilint/YOLOv5m/resolve/4545117add8fb3bea343d944e3f6e91ee0b4910c/yolov5m.onnx \
  -o models/mobilint_model_zoo/yolov5m/yolov5m.onnx
curl -L \
  https://huggingface.co/mobilint/YOLOv8s-pose/resolve/8d63aa2377c0cd180af965bd635e73ff0021af99/yolov8s-pose.onnx \
  -o models/mobilint_model_zoo/yolov8s-pose/yolov8s-pose.onnx

sha256sum models/mobilint_model_zoo/yolov5m/yolov5m.onnx \
  models/mobilint_model_zoo/yolov8s-pose/yolov8s-pose.onnx
```

컴파일 도구는 위 두 해시와 동적 batch 입출력 계약이 모두 맞아야 공식
Model Zoo 모델로 승인한다. YOLOv5m은 compiler가 제거하는 Detect decode와 같은
세 raw head를 추출해도 framework decoder 결과가 같은지 별도로 검증한다.

## CPU 기준선

공식 ONNX와 프레임워크의 전처리·후처리를 먼저 CPU에서 검증한다. YOLOv5m은 전체 graph와 raw-head graph를 비교한다.
최종 Regulus 정확도 판정은 Ultralytics validation 조건인
`conf=0.001`, YOLOv5m `IoU=0.65`/multi-label, YOLOv8s-pose `IoU=0.7`,
`max_nms=30000`, `max_det=300`으로 수행한다. 작은 smoke subset 수치는
공식 전체 COCO 수치와 직접 비교하지 않는다.

## Regulus MXQ 컴파일

컴파일은 x86-64 Ubuntu 22.04의 qbcompiler 1.2 환경에서 수행한다. 공식 Model
Zoo의 `best_result.json` 설정을 compiler API 값으로 변환해 적용한다.

| 모델 | percentile 인자 | top-k ratio | method/mode/output |
| --- | ---: | ---: | --- |
| YOLOv5m | `0.9872346388350748` | `0.004753684085368` | `1/1/1` |
| YOLOv8s-pose | `0.9880598600374023` | `0.0072453577151727145` | `1/1/1` |

```bash
cd framework

python tools/mobilint_regulus_compile.py \
  --model yolov5m \
  --onnx models/mobilint_model_zoo/yolov5m/yolov5m.onnx \
  --calibration-source datasets/coco128/images/train2017 \
  --calibration-count 100 --input-mode float32 \
  --calibration-method 1 --calibration-mode 1 \
  --calibration-output-mode 1 \
  --calibration-percentile 0.9872346388350748 \
  --calibration-topk-ratio 0.004753684085368 \
  --onnx-parser new --compiler-device cuda \
  --target-device regulus-ra \
  --output-dir artifacts/regulus-mobilint-model-zoo-recipe

python tools/mobilint_regulus_compile.py \
  --model yolov8s-pose \
  --onnx models/mobilint_model_zoo/yolov8s-pose/yolov8s-pose.onnx \
  --calibration-source datasets/coco/images/val2017 \
  --calibration-count 100 --input-mode float32 \
  --calibration-method 1 --calibration-mode 1 \
  --calibration-output-mode 1 \
  --calibration-percentile 0.9880598600374023 \
  --calibration-topk-ratio 0.0072453577151727145 \
  --onnx-parser new --compiler-device cuda \
  --target-device regulus-ra \
  --output-dir artifacts/regulus-mobilint-model-zoo-recipe
```

이 recipe의 MXQ 입력 계약은 normalized float32/NHWC다. 시험한 ResNet50 MXQ는
raw uint8/NHWC 계약이므로 모델별 MXQ dtype을 동일하다고 가정하면 안 된다.
프레임워크는 실행 전에 실제 MXQ의 shape와 dtype을 검사한다.

## 실기기 검증 결과

동일한 입력에서 ONNX, MBLT, MXQ의 출력을 비교하고 동일 instance에서 `Model.infer()`를 반복해 재현성을 확인한다.
NPU-only 실행 여부와 정확도 동등성은 따로 판정한다.

qbcompiler/qbruntime 1.2로 직접 만든 세 모델의 Regulus MXQ는 정확도 동등성이 확인되지 않았다.
현재 YOLO recipe는 Mobilint Model Zoo의 Aries reference calibration 값을 Regulus RA에 적용한다.
Mobilint가 승인한 Regulus용 MXQ 또는 전용 compiler recipe로 품질을 검증하기 전에는 성능 비교에서 제외한다.

## 보드 실행 예

```bash
cd /root/ml-hw-benchmark

python3 src/main.py --model resnet50 --target mobilint-regulus \
  --artifact /path/to/candidate-resnet50.mxq \
  --dataset datasets/imagenet_1k --layout NHWC --batch-size 1 \
  --warmup 10 --max-steps 3000 --no-compile \
  --results-path results/regulus-v1.2-resnet50-3000.csv
```

YOLO 계열은 새 MXQ를 만든 뒤 먼저 10~20장 smoke accuracy를 통과해야 full run을
허용한다. `npu_only_verified=True`만으로 정확도 동등성이 입증되는 것은 아니다.

## 비교 범위

Jetson+M.2 NPU와 Regulus SOM의 물리적 호스트 보드는 같게 만들 수 없다. 비교 시
동일 모델 weight, 데이터셋, batch, warmup, 전처리, E2E 측정 구간을 고정하고
각 벤더의 NPU-only binding을 기록한다. 따라서 결과 명칭은 “동일 보드의 NPU
비교”가 아니라 “조건을 표준화한 전체 시스템 비교”로 표기한다.
