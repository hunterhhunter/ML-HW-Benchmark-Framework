# 외부 구성요소의 라이선스 원문

이 디렉터리의 허가문은 아래에 명시된 외부 구성요소에 한해 제공한다.
프로젝트 자체 코드의 라이선스는 아직 지정하지 않았다. 구성요소별 사용 위치와
설치 범위는 [제3자 고지](../THIRD_PARTY_NOTICES.md)와
[출처 목록](../docs/licensing/provenance.csv)에서 확인할 수 있다.

## 소스 및 웹에 함께 제공하는 고지

| 대상 | 원문 및 출처 |
|---|---|
| Vite React TypeScript 템플릿의 설정과 웹 자산 | [MIT 허가문](Vite-template-MIT.txt) · [Vite v8.0.4](https://github.com/vitejs/vite/blob/v8.0.4/LICENSE) |
| React, React DOM, Scheduler, Chart.js, react-chartjs-2, @kurkle/color | [웹 고지 전문](../frontend/public/third-party-licenses.txt) · [설치 버전](../frontend/package-lock.json) |

웹 콘솔 하단의 **오픈소스 라이선스**에서 위 웹 고지를 열 수 있다.
Vite가 빌드할 때 고지 파일을 `dist/third-party-licenses.txt`로 복사한다.
잠금 파일이 바뀌면 저장소 루트에서 다음 순서로 목록을 갱신한 뒤 변경 내용을 검토한다.

```sh
cd frontend
npm ci
node scripts/third-party-licenses.mjs
node scripts/third-party-licenses.mjs --check
```

스크립트는 잠금 파일에서 개발용으로 분류되지 않은 각 패키지의 최상위
라이선스와 고지 파일을 읽고 Vite 템플릿 허가문을 함께 싣는다. 실제 배포 전에는
번들에 포함된 코드, 로고와 그 밖의 자산이 이 목록과 일치하는지 확인한다.

## 설치하거나 참조하는 외부 구성요소

| 대상 | 원문 및 출처 |
|---|---|
| Ultralytics와 YOLOv5 | [AGPL-3.0](AGPL-3.0.txt) · [8.4.24](https://github.com/ultralytics/ultralytics/blob/v8.4.24/LICENSE) · [YOLOv5 86fd1ab](https://github.com/ultralytics/yolov5/blob/86fd1ab270cb2f7e53ee7412cd4a0650bf4bcc51/LICENSE) · [THOP 2.0.18의 같은 라이선스](https://github.com/ultralytics/thop/blob/v2.0.18/LICENSE) |
| ONNX 등 Apache-2.0 구성요소 | [Apache-2.0](Apache-2.0.txt) · [ONNX 1.20.1](https://github.com/onnx/onnx/blob/v1.20.1/LICENSE) |
| IREE | [Apache-2.0 본문, LLVM 예외 및 로고 안내](IREE-3.10.0.txt) · [3.10.0](https://github.com/iree-org/iree/blob/v3.10.0/LICENSE) |
| ONNX Runtime | [MIT 허가문](ONNX-Runtime-MIT.txt) · [1.24.4](https://github.com/microsoft/onnxruntime/blob/v1.24.4/LICENSE) |
| HailoRT의 MIT 적용 부분 | [4.24.0 허가문](HailoRT-4.24.0-MIT.txt) · [원본](https://github.com/hailo-ai/hailort/blob/v4.24.0/hailort/LICENSE) · [5.3.0 허가문](HailoRT-5.3.0-MIT.txt) · [원본](https://github.com/hailo-ai/hailort/blob/v5.3.0/hailort/LICENSE) |
| Mobilint Model Zoo 코드 | [BSD-3-Clause 허가문](Mobilint-Model-Zoo-BSD-3-Clause.txt) · [원본](https://github.com/mobilint/mblt-model-zoo/blob/master/LICENSE) |
| COCO API | [저작권 및 재배포 조건](COCO-API.txt) · [원본](https://github.com/ppwwyyxx/cocoapi/blob/master/license.txt) |
| SQuAD 평가 코드 | [MIT 허가문](SQuAD-MIT.txt) · [원본](https://github.com/rajpurkar/SQuAD-explorer/blob/master/LICENSE) |

외부 패키지와 모델을 다시 배포할 때에는 해당 공급본의 추가 라이선스,
저작권 표시 및 NOTICE도 확인한다. 이 목록에는 사용자가 별도로 설치하는
장치 SDK의 계약서나 전체 컨테이너의 모든 의존성이 포함되어 있지 않다.
