# 외부 구성요소의 라이선스 원문

이 디렉터리의 허가문은 아래에 명시된 외부 구성요소에 한해 제공한다.
프로젝트 자체 코드의 라이선스는 아직 지정하지 않았다. 구성요소별 사용 위치와
설치 범위는 [제3자 고지](../THIRD_PARTY_NOTICES.md)와
[출처 목록](../docs/licensing/provenance.csv)에서 확인할 수 있다.

**저장소 사본**은 이 저장소에 포함된 파일이다. **외부 원문**은 확인한 버전의
커밋에 고정한 텍스트 파일이다. 외부 접속이 제한된 환경에서는 저장소 사본을 열면 된다.

## 소스 및 웹에 함께 제공하는 고지

| 대상 | 저장소 사본 | 출처 |
|---|---|---|
| Vite React TypeScript 템플릿의 설정과 웹 자산 | [MIT 허가문](Vite-template-MIT.txt) | [Vite v8.0.4](https://raw.githubusercontent.com/vitejs/vite/7339bdc915c297e16e6530f6ebcbb2509cb57f24/LICENSE) |
| React, React DOM, Scheduler, Chart.js, react-chartjs-2, @kurkle/color | [웹 고지 전문](../frontend/public/third-party-licenses.txt) | [설치 버전](../frontend/package-lock.json) |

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

| 대상 | 저장소 사본 | 외부 원문 |
|---|---|---|
| Ultralytics, YOLOv5, `ultralytics-thop` | [AGPL-3.0](AGPL-3.0.txt) | [Ultralytics 8.4.24](https://raw.githubusercontent.com/ultralytics/ultralytics/e95ce53a7f7ffbc695d012bd755345adc7d84926/LICENSE) · [YOLOv5 86fd1ab](https://raw.githubusercontent.com/ultralytics/yolov5/86fd1ab270cb2f7e53ee7412cd4a0650bf4bcc51/LICENSE) · [ultralytics-thop 2.0.18](https://raw.githubusercontent.com/ultralytics/thop/e58d3055063f10d3331c803bada885f40c916f18/LICENSE) |
| ONNX 등 Apache-2.0 구성요소 | [Apache-2.0](Apache-2.0.txt) | [ONNX 1.20.1](https://raw.githubusercontent.com/onnx/onnx/d3f6b795aedb48eaecc881bf5e8f5dd6efbe25b3/LICENSE) |
| IREE | [Apache-2.0 본문, LLVM 예외 및 로고 안내](IREE-3.10.0.txt) | [IREE 3.10.0](https://raw.githubusercontent.com/iree-org/iree/ae97779f59a81bc56f804927be57749bb22548fa/LICENSE) |
| ONNX Runtime | [MIT 허가문](ONNX-Runtime-MIT.txt) | [ONNX Runtime 1.24.4](https://raw.githubusercontent.com/microsoft/onnxruntime/2d924974ef147392ced8409d36bd6d2e7fcc8a74/LICENSE) |
| HailoRT의 MIT 적용 부분 | [4.24.0 허가문](HailoRT-4.24.0-MIT.txt) | [HailoRT 4.24.0](https://raw.githubusercontent.com/hailo-ai/hailort/63adffec12da88f1e7cfdc07f2e07681671e83e8/hailort/LICENSE) |
| HailoRT의 MIT 적용 부분 | [5.3.0 허가문](HailoRT-5.3.0-MIT.txt) | [HailoRT 5.3.0](https://raw.githubusercontent.com/hailo-ai/hailort/d503417f2a0db186a838390fb08690c4ea0f415e/hailort/LICENSE) |
| Mobilint Model Zoo 코드 (보관된 참조본) | [BSD-3-Clause 허가문](Mobilint-Model-Zoo-BSD-3-Clause.txt) | [mobilint/mblt-model-zoo · f8c6367](https://raw.githubusercontent.com/mobilint/mblt-model-zoo/f8c63679802ac01455b3e31f3fe063703b8526e2/LICENSE) |
| pycocotools 2.0.11 (COCO API 배포용 포크) | [저작권 및 재배포 조건](COCO-API.txt) | [ppwwyyxx/cocoapi · ac87f50](https://raw.githubusercontent.com/ppwwyyxx/cocoapi/ac87f5077ad6b8864c2dc5e93d14cae62d1db05a/license.txt) |
| SQuAD 평가 코드 | [MIT 허가문](SQuAD-MIT.txt) | [rajpurkar/SQuAD-explorer](https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/eee5fdbf62f8613a7812b03419e6b29617b74fd1/LICENSE) |

외부 패키지와 모델을 다시 배포할 때에는 해당 공급본의 추가 라이선스,
저작권 표시 및 NOTICE도 확인한다. 이 목록에는 사용자가 별도로 설치하는
장치 SDK의 계약서나 전체 컨테이너의 모든 의존성이 포함되어 있지 않다.
