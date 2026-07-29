# YOLOv8s Segmentation/Pose ONNX 검증 기록

- 검증일: 2026-07-29
- GPU: NVIDIA GeForce RTX 5070 Ti (16,303 MiB)
- NVIDIA 드라이버: 580.173.02
- ONNX Runtime GPU: 1.24.4
- pycocotools: 2.0.11

## 모델과 데이터

Ultralytics의 정확한 `yolov8s-seg`, `yolov8s-pose` 가중치를 동적 배치/해상도 ONNX로 내보내고 ONNX Runtime에서 직접 실행했다.

| 모델 | ONNX 크기 | 입력 | 출력 |
| --- | ---: | --- | --- |
| yolov8s-seg | 47,751,907 bytes | `images [batch,3,height,width]` | `output0 [batch,116,anchors]`, `output1 [batch,32,mask_height,mask_width]` |
| yolov8s-pose | 46,985,780 bytes | `images [batch,3,height,width]` | `output0 [batch,56,anchors]` |

공식 COCO 2017 validation 데이터와 annotation을 HTTPS 인증서 검증이 가능한 공식 S3 엔드포인트에서 받았다.

- 이미지: 5,000개
- instance segmentation annotation: 36,781개, category 80개
- person keypoint annotation: 11,004개, category 1개
- 실제 smoke test 입력: image ID 139, `000000000139.jpg`, 640x426

## 실제 런타임 검증

실제 이미지 한 장을 DataLoader → preprocessor → ONNX Runtime → decoder/postprocessor → 공식 `pycocotools.COCOeval` 전체 경로로 실행했다. CUDA 검증은 세션의 활성 provider에 `CUDAExecutionProvider`가 없으면 실패하도록 구성해 CPU fallback을 성공으로 오인하지 않게 했다.

```text
.venv/bin/python -m pytest tests/test_yolov8_onnx_runtime.py -v -k cpu
.venv/bin/python -m pytest tests/test_yolov8_onnx_runtime.py -v -k cuda
```

`--max-steps 1`로 전체 경로를 먼저 점검한다. COCO validation 전체를 평가하려면 `--max-steps`를 생략한다. CUDA 실행에서는 활성 provider를 확인한다.

## 회귀 검증

```text
.venv/bin/python -m pytest tests/ -q
```
