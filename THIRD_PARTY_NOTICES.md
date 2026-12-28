# 제3자 소프트웨어 및 자산 고지

프로젝트 자체 코드의 라이선스는 아직 지정하지 않았다.
이 문서는 제3자 자료의 이용 조건만 안내한다. 외부 코드와 자산의 권리는 각 권리자에게 있다.
표에 적힌 라이선스는 해당 외부 구성요소에 적용된다. 기기용 모델과 컴파일 산출물의 이용·재배포 조건은 별도로 확인한다.

[라이선스 원문 안내](LICENSES/README.md) · [파일별 출처](docs/licensing/provenance.csv) · [모델과 데이터셋](docs/licensing/models-and-datasets.md)

출처 목록의 `first_path_commit`은 이 저장소에서 해당 경로를 처음 추가한 커밋이다.
`revision`은 비교한 외부 판본이며 `upstream_license`는 그 외부 자료의 조건을 나타낸다.
`비교 대상`은 구현 방법이나 입출력 규약이 유사해 대조한 경우다.
코드 차용 여부를 확인하려면 원본과 작성 이력을 함께 살펴야 한다.

## 저장소에 포함된 웹 템플릿

다음 파일은 [Vite v8.0.4의 React TypeScript 템플릿](https://github.com/vitejs/vite/tree/v8.0.4/packages/create-vite/template-react-ts)과 내용이 같다.

- `frontend/.gitignore`, `frontend/eslint.config.js`, `frontend/src/main.tsx`
- `frontend/tsconfig.json`, `frontend/tsconfig.app.json`, `frontend/tsconfig.node.json`
- `frontend/public/favicon.svg`, `frontend/public/icons.svg`
- `frontend/src/assets/hero.png`, `frontend/src/assets/react.svg`, `frontend/src/assets/vite.svg`

`frontend/README.md`, `frontend/src/index.css`, `frontend/vite.config.ts`는 최초 추가 당시
같은 템플릿과 일치했으며 이후 수정됐다.

Copyright (c) 2019-present, VoidZero Inc. and Vite contributors.
복사본을 배포할 때 [Vite MIT 허가문과 저작권 표시](LICENSES/Vite-template-MIT.txt)를 함께 제공한다.
제품 이름과 로고의 상표 사용 조건은 별도로 확인한다.

## 런타임·컴파일러·장치 모니터

[런타임 등록부](framework/src/runtimes/__init__.py)의 이름을 기준으로 정리했다.
버전은 [공통 요구사항](framework/requirements.txt) 또는 [장치별 실행 환경 기록](docs/execution-environments.md)에 따른다.
**별도 설치** 항목은 해당 장치의 공식 배포처에서 준비한다. **재배포 미확인** 항목은 공급자의 허가 범위를 확인한 뒤 배포물에 포함한다.

| 등록 이름 | 외부 구성요소 및 조건 | 설치·배포 범위 |
|---|---|---|
| `onnxruntime` | [ONNX Runtime 1.24.4](https://raw.githubusercontent.com/microsoft/onnxruntime/2d924974ef147392ced8409d36bd6d2e7fcc8a74/LICENSE) MIT, Copyright (c) Microsoft Corporation. [ONNX 1.20.1](https://raw.githubusercontent.com/onnx/onnx/d3f6b795aedb48eaecc881bf5e8f5dd6efbe25b3/LICENSE) Apache-2.0 | 기본 설치에 `onnxruntime-gpu`가 들어간다. GPU 라이브러리와 wheel의 추가 고지를 확인한다. |
| `tensorrt` | [TensorRT SDK 최신 안내](https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html), [CUDA 12.8.1](https://docs.nvidia.com/cuda/archive/12.8.1/eula/index.html), [cuDNN 9.10.2](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.10.2/reference/eula.html)의 NVIDIA 약관 | TensorRT는 [별도 설치](docs/vendors/nvidia/tensorrt-native-runtime.md). 기본 설치의 [cuda-bindings 12.9.4](https://pypi.org/project/cuda-bindings/12.9.4/) ([배포 정보](https://pypi.org/pypi/cuda-bindings/12.9.4/json))를 포함해 실제 설치한 각 SDK와 패키지의 약관을 확인한다. |
| `vllm` | [vLLM](https://raw.githubusercontent.com/vllm-project/vllm/0cdaf5826da070d6bd38743e7b5c8988482d92dd/LICENSE) Apache-2.0 | 별도 설치. 플러그인과 모델은 각각 별도 조건을 따른다. |
| `iree` | [IREE 3.10.0](LICENSES/IREE-3.10.0.txt) Apache-2.0 및 LLVM 예외. 로고·아트워크는 별도 조건 | 현재 실행은 비활성 상태다. 기본 설치에 컴파일러와 런타임이 포함된다. |
| `mock_npu` | [테스트용 구현](framework/src/runtimes/mock_npu_rt.py) | 별도 장치 SDK를 사용하지 않는다. |
| `hailort` | [HailoRT 4.24.0](https://raw.githubusercontent.com/hailo-ai/hailort/63adffec12da88f1e7cfdc07f2e07681671e83e8/README.md) 및 [5.3.0](https://raw.githubusercontent.com/hailo-ai/hailort/d503417f2a0db186a838390fb08690c4ea0f415e/README.md)의 `Licenses` 절에 따르면 libhailort, pyhailort, hailortcli는 MIT | Python 연동부는 별도 설치한 `hailo_platform`을 사용한다. GStreamer 플러그인 hailonet은 LGPL-2.1이다. |
| `deepx` | [DX-RT 3.4.0](https://raw.githubusercontent.com/DEEPX-AI/dx_rt/6fa47cf2c15943f7de9622559deedd7e8ff2f86d/LICENSE) 및 DX-COM 2.3.0 배포본의 LICENSE. Copyright (C) 2018- DEEPX Ltd. | 인가된 사용자·조직에 한정하며 무단 공유를 금지한다. [설치 가이드](docs/vendors/deepx/deepx-setup.md)에 따라 `dx_engine`과 `dxcom`을 별도로 준비한다. |
| `mobilint` | Regulus의 `qbruntime` 1.2.0과 ARIES의 1.3.2, `qbcompiler`, `mbltml` 재배포 미확인 | [벤더 제공 wheel](docs/vendors/mobilint/mobilint-bert-compilation.md)을 별도 설치한다. |
| `mobilint_llm` | [Mobilint Model Zoo 보관본 f8c6367](https://raw.githubusercontent.com/mobilint/mblt-model-zoo/f8c63679802ac01455b3e31f3fe063703b8526e2/LICENSE) 코드 BSD-3-Clause, Copyright (c) 2025, Mobilint, Inc. | 별도 설치. 설치한 코드의 판본은 미확인이다. 모델 가중치와 장치 SDK에는 각 공급 조건이 적용된다. |
| `rbln` | [rebel-compiler 0.11.0](https://docs.rbln.ai/v0.11.0/getting_started/installation_guide.html)의 `rebel` 모듈, `rbln-smi`와 드라이버 재배포 미확인 | [Rebellions 설치 가이드](docs/vendors/rebellions/rbln-setup.md)에 따라 SDK를 별도로 설치한다. |
| `rbln_vllm` | [optimum-rbln 0.11.0.post1](https://pypi.org/project/optimum-rbln/0.11.0.post1/) ([배포 정보](https://pypi.org/pypi/optimum-rbln/0.11.0.post1/json)) 및 [vllm-rbln 0.11.0](https://pypi.org/project/vllm-rbln/0.11.0/) Apache-2.0 | [전용 환경](docs/vendors/rebellions/rbln-vllm-setup.md)에 설치한다. 하위 SDK의 조건은 별도로 확인한다. |
| `furiosa_llm` | [Furiosa-LLM 2026.3.0](https://pypi.org/project/furiosa-llm/2026.3.0/) 배포 페이지에 Apache Software License로 표기 | 별도 설치. 정확한 라이선스 판본과 네이티브 라이브러리의 조건은 공급본을 확인한다. |
| `furiosa_torch` | [Furiosa Torch 2026.3.0](https://pypi.org/project/furiosa-torch/2026.3.0/) 및 [furiosa-smi-py](https://pypi.org/project/furiosa-smi-py/) ([배포 정보](https://pypi.org/pypi/furiosa-smi-py/json)) 재배포 미확인 | [별도 환경](framework/requirements-furiosa-torch.txt)에 설치하고 컴파일러와 관리 도구를 각각 확인한다. |

[모니터](framework/src/monitors/)는 장치에 따라 위 SDK와 관리 도구를 사용한다.
시스템 통계에는 [psutil 7.2.2](https://raw.githubusercontent.com/giampaolo/psutil/9eea97dd6f1d16ea33f5144c8925f1ce7a0688e1/LICENSE) (BSD-3-Clause),
INA3221 센서에는 [smbus2](https://raw.githubusercontent.com/kplindegaard/smbus2/752691199b8a06c65b6dd45d2f459a4be9d4c123/LICENSE) (MIT),
NVIDIA 장치에는 [nvidia-ml-py](https://pypi.org/project/nvidia-ml-py/)의 `pynvml`과 CUDA 바인딩을 사용한다.
[Prometheus Python Client 0.24.1](https://pypi.org/project/prometheus-client/0.24.1/) ([배포 정보](https://pypi.org/pypi/prometheus-client/0.24.1/json))은 Apache-2.0 AND BSD-2-Clause로 표시되며 LICENSE와 NOTICE를 제공한다.

## 모델 준비와 전·후처리

- **YOLO 준비 도구** · [Ultralytics 8.4.24](https://raw.githubusercontent.com/ultralytics/ultralytics/e95ce53a7f7ffbc695d012bd755345adc7d84926/LICENSE)와 [ultralytics-thop 2.0.18](https://raw.githubusercontent.com/ultralytics/thop/e58d3055063f10d3331c803bada885f40c916f18/LICENSE)은 [AGPL-3.0](LICENSES/AGPL-3.0.txt)이다.
  THOP는 [Ultralytics가 배포하는 포크](https://pypi.org/project/ultralytics-thop/2.0.18/)를 사용한다. 두 패키지 모두 [공통 요구사항](framework/requirements.txt)에 들어 있어 [기본 설치](framework/install.sh)와 [Docker 이미지 빌드](docker/Dockerfile)에서 설치된다.
  [YOLOv5](framework/models/prepare_yolov5m.py), [YOLOv8](framework/models/prepare_yolov8_vision.py) 준비 스크립트와 [Furiosa 재현 도구](framework/tools/furiosa_compile_repro.py)가 Ultralytics를 직접 불러온다.
  [Mobilint](framework/tools/mobilint_compile_recipes/yolov5m.py)와 [Rebellions](framework/tools/rbln_compile_recipes/yolov5m/compile.py)의 컴파일 도구는 별도로 받아 둔 [YOLOv5 86fd1ab](https://raw.githubusercontent.com/ultralytics/yolov5/86fd1ab270cb2f7e53ee7412cd4a0650bf4bcc51/LICENSE) (AGPL-3.0) 코드를 불러온다.
  배포자는 프로그램의 결합 범위와 [AGPL 제4–6절](LICENSES/AGPL-3.0.txt#L183-L329)의 원문·수정 표시 및 대응 소스 제공 조건을 검토한다. AGPL 적용 프로그램을 수정해 네트워크를 통해 제공할 때는 [제13절](LICENSES/AGPL-3.0.txt#L540-L559)의 원격 사용자 대상 소스 제공 조건도 확인한다. [Ultralytics 별도 라이선스 안내](https://www.ultralytics.com/license)
- **영상 전·후처리** · [전처리기](framework/src/preprocessor/)와 [디코더](framework/src/decoders/)의 리사이즈, 패딩, NMS, 포즈 및 마스크 처리에는 모델별 연산 규약이 있다. 같은 규약을 따르는 구현과 외부 코드를 직접 불러오는 경로를 [파일별로 구분했다](docs/licensing/provenance.csv).
- **이미지 처리 라이브러리** · [NumPy](https://raw.githubusercontent.com/numpy/numpy/8bcb2e72e67c343e55165e6064fe6a9dc011e954/LICENSE.txt), [Pillow](https://raw.githubusercontent.com/python-pillow/Pillow/5158d98c807e719c5938aa3886913ef0ea6814e9/LICENSE), [PyTorch](https://raw.githubusercontent.com/pytorch/pytorch/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/LICENSE), [torchvision](https://raw.githubusercontent.com/pytorch/vision/8ac84ee75afb1c327902156b5336f56ad63b7e2f/LICENSE)의 원문과 배포본에 포함된 외부 라이브러리 고지를 유지한다.
  [opencv-python 래퍼](https://raw.githubusercontent.com/opencv/opencv-python/4ddfc013fd1f13d9b9e379dbebf2cdbeb052e7f8/LICENSE.txt)는 MIT, [OpenCV 4.13.0](https://raw.githubusercontent.com/opencv/opencv/fe38fc608f6acb8b68953438a62305d8318f4fcd/LICENSE)은 Apache-2.0이다.
  `opencv-python` 4.13.0.92 wheel의 [`LICENSE-3RD-PARTY.txt`](https://raw.githubusercontent.com/opencv/opencv-python/4ddfc013fd1f13d9b9e379dbebf2cdbeb052e7f8/LICENSE-3RD-PARTY.txt)에는 FFmpeg (LGPL-2.1)와 Linux GUI 빌드의 Qt 5 (LGPL-3.0)도 포함된다.
- **평가와 토큰화** · [pycocotools 2.0.11](https://pypi.org/project/pycocotools/2.0.11/)은 [COCO API](https://github.com/cocodataset/cocoapi)의 배포용 포크다. [이 버전의 허가문](https://raw.githubusercontent.com/ppwwyyxx/cocoapi/ac87f5077ad6b8864c2dc5e93d14cae62d1db05a/license.txt)은 BSD 2-Clause 조건을 명시한다. Copyright (c) 2014, Piotr Dollar and Tsung-Yi Lin.
  [SQuAD 평가 코드](https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/eee5fdbf62f8613a7812b03419e6b29617b74fd1/LICENSE)는 MIT, [Transformers](https://raw.githubusercontent.com/huggingface/transformers/753d61104116eefc8ffc977327b441ee0c8d599f/LICENSE)와 [Tokenizers](https://raw.githubusercontent.com/huggingface/tokenizers/f383101a26663708484cac0727792aad74f78234/LICENSE)는 Apache-2.0이다. 평가 데이터와 토크나이저 자산에는 개별 약관이 적용된다.
- **MLPerf 참조** · [ResNet 전처리](framework/src/preprocessor/strategies.py)는 [MLCommons Inference](https://raw.githubusercontent.com/mlcommons/inference/a2d775dfc1a7a770f89ad32a179c4f7645e1f7e8/LICENSE.md) (Apache-2.0)의 알고리즘을 참고해 구현했다. [LoadGen 어댑터](framework/src/adapters/loadgen_adapter.py)는 비활성 예제다. `async_queue` 결과는 공식 MLPerf 결과가 아니다.

## 배포물별 확인 사항

1. **웹 화면** · [잠금 파일](frontend/package-lock.json)에 기록된 React, React DOM, Scheduler, Chart.js, react-chartjs-2, @kurkle/color는 MIT다. 빌드 결과에 [웹 저작권·허가문](frontend/public/third-party-licenses.txt)을 포함하고 번들 구성이 바뀌면 고지를 갱신한다.
2. **웹 API** · [요구사항](backend/requirements.txt)의 [FastAPI](https://raw.githubusercontent.com/fastapi/fastapi/daed8bb9bb6b89cfff877aa7014fe82d6352add1/LICENSE)와 [Pydantic](https://raw.githubusercontent.com/pydantic/pydantic/9b7d695f1a77d838387f71b3051546bc5a7b918e/LICENSE)은 MIT, [Uvicorn](https://pypi.org/project/uvicorn/)은 BSD-3-Clause다. 실제 설치된 버전과 추가 의존성까지 확인한다.
3. **컨테이너** · [Dockerfile](docker/Dockerfile)은 `/app/THIRD_PARTY_NOTICES.md`와 `/app/LICENSES/`에 이 고지와 원문을 복사한다. 이미지의 CUDA·cuDNN 베이스, OS 패키지, Python wheel 및 웹 번들을 점검한다. 해당 배포본의 라이선스 원문, 저작권·면책 문구, 수정 표시와 적용되는 NOTICE를 제공한다. LGPL 등 소스 제공이나 라이브러리 교체 관련 조건이 있는 항목은 실제 포함한 바이너리를 기준으로 이행한다.

웹 고지 경로는 소스 트리의 `frontend/public/third-party-licenses.txt`, 컨테이너의 `/app/frontend/dist/third-party-licenses.txt`이다.

이 목록은 주요 의존성과 출처를 정리한 것이다. 전체 구성과 전달해야 하는 고지는 실제 배포본을 기준으로 확인한다.
