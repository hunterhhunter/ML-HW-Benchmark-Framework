# 모델·토크나이저·데이터셋 이용 조건

이 저장소는 [모델 준비 스크립트](../../framework/models/README.md)와
[데이터 준비 스크립트](../../framework/datasets/README.md)를 제공한다.
가중치, 토크나이저, 평가 데이터와 장치용 모델에는 각 공급자의 조건이 적용된다.
[모델 프로필](../../framework/src/core/model_profiles.py)에 따라 첫 실행 중
자동으로 다운로드할 수 있으므로 실행 전에 필요한 접근 승인과 이용 범위를 확인한다.

아래 표는 기본 프로필과 주요 선택 경로를 정리한 것이다. 다른 체크포인트나
로컬 자료를 지정하면 실제 사용한 판본의 약관을 확인한다. **재배포 조건 미확인**은
해당 자료를 공개 배포본에 포함할 근거가 아직 없다는 의미다.

## 모델과 토크나이저

Kalray, csarron, TextAttack, Mobilint의 모델 카드는 각 배포자가 제공한 판본을 설명한다.
여기에 표시된 조건은 해당 판본에 한정된다.

| 사용 경로 | 배포본과 조건 | 배포 시 확인할 사항 |
|---|---|---|
| ResNet50 | 기본 [Kalray/resnet50](https://huggingface.co/Kalray/resnet50) 모델 카드는 Apache-2.0을 표시한다. [Mobilint 컴파일 레시피](../../framework/tools/mobilint_compile_recipes/contracts.py)는 [torchvision의 IMAGENET1K_V2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html)를 사용한다. | 두 출처를 구분한다. [torchvision의 가중치 안내](https://docs.pytorch.org/vision/stable/models.html)에 따라 학습 데이터에서 유래하는 조건도 확인한다. |
| YOLOv5m·YOLOv8 | [YOLOv5 준비](../../framework/models/prepare_yolov5m.py)와 [YOLOv8 준비](../../framework/models/prepare_yolov8_vision.py)는 Ultralytics에서 가중치를 취득할 수 있다. | [Ultralytics의 AGPL-3.0 및 별도 계약 안내](https://www.ultralytics.com/license)를 확인한다. [기본 설치 목록](../../framework/requirements.txt)의 도구와 실제 가중치, 내보낸 모델의 허가 범위를 각각 검토한다. |
| BERT 질의응답 | [csarron/bert-base-uncased-squad-v1](https://huggingface.co/csarron/bert-base-uncased-squad-v1)은 MIT로 표시된다. | 모델과 토크나이저에 동봉된 저작권 표시와 허가문을 보존한다. |
| BERT 감성 분류 | [TextAttack SST-2](https://huggingface.co/textattack/bert-base-uncased-SST-2) 체크포인트는 재배포 조건 미확인. [텍스트 준비 스크립트](../../framework/datasets/prepare_text_numpy.py)의 기본 토크나이저는 [bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased)다. | 기본 BERT에 표시된 Apache-2.0과 미세 조정한 가중치의 조건을 각각 확인한다. |
| TTM | [Granite TTM-R2](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2)와 [Granite TTM-R1](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r1)은 Apache-2.0으로 표시된다. | [R2 다운로드 코드](../../framework/src/core/time_series/ttm_r2/download.py)는 원격 `main`을 참조한다. 내려받은 판본의 커밋과 가중치 해시를 보관한다. |
| PatchTST | [IBM Granite판](https://huggingface.co/ibm-granite/granite-timeseries-patchtst)은 Apache-2.0, [IBM Research판](https://huggingface.co/ibm-research/patchtst-fm-r1)은 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)이다. | 연구판은 비상업적 이용, 저작자 표시, 변형본을 공유할 때의 동일조건변경허락 요건을 확인한다. |

**PatchTST는 입력 파일로 판본을 확인한다.** [내보내기 스크립트](../../framework/models/prepare_patchtst.py)의
기본 입력은 `ibm-granite/granite-timeseries-patchtst`이지만 기본 출력 경로에는
`ibm-research_patchtst-fm-r1-ONNX`가 쓰인다. [Furiosa 재현 도구](../../framework/tools/reproduce_furiosa_compile_failures.py)에는
연구판 이름을 쓰는 로컬 입력 경로도 있다. 원본 저장소 ID, 커밋과 입력 파일 해시를
기준으로 판본을 구분한다.

### Llama

[3.1 기본 모델](../../framework/models/prepare_llama_3_1_8b.py)과
[3.2 기본 모델](../../framework/models/prepare_llama_3_2_3b.py)은 Meta에서,
[Mobilint용 Instruct 모델](../../framework/models/prepare_mobilint_llm.py)은
[Mobilint 3.1](https://huggingface.co/mobilint/Llama-3.1-8B-Instruct-aries-rb) 또는
[Mobilint 3.2](https://huggingface.co/mobilint/Llama-3.2-3B-Instruct-aries-rb) 등에서 취득한다.
두 링크는 준비 스크립트가 배치 크기 1에서 요청하는 모델 ID의 최종 연결 주소다.
[Rebellions용 준비 도구](../../framework/tools/prepare_rbln_vllm_model.py)는 Meta의 Instruct 판본을 참조한다.

- Meta의 Llama 3.1 [계약](https://raw.githubusercontent.com/meta-llama/llama-models/a059b09c423d05633c039e1874581da5f855b044/models/llama3_1/LICENSE)과 [허용 사용 정책](https://raw.githubusercontent.com/meta-llama/llama-models/a059b09c423d05633c039e1874581da5f855b044/models/llama3_1/USE_POLICY.md) 또는 Llama 3.2 [계약](https://raw.githubusercontent.com/meta-llama/llama-models/a059b09c423d05633c039e1874581da5f855b044/models/llama3_2/LICENSE)과 [허용 사용 정책](https://raw.githubusercontent.com/meta-llama/llama-models/a059b09c423d05633c039e1874581da5f855b044/models/llama3_2/USE_POLICY.md)을 판본에 맞게 확인한다. 실제 공급처의 추가 조건도 확인한다.
- 가중치, 토크나이저, 채팅 템플릿, 변환본을 제공하거나 이를 사용하는 제품·서비스를 공개할 때 각 계약 제1조의 적용 범위를 확인한다. 해당하는 경우 계약문을 동봉하고 `Built with Llama`를 눈에 띄게 표시하며, 배포하는 자료의 `Notice` 파일에 해당 버전의 지정 문구를 그대로 넣는다.
- [전처리 코드](../../framework/src/preprocessor/strategies.py)에 포함된 대체 채팅 템플릿과 모델에서 내려받은 토크나이저 설정의 출처도 구분한다.

## 데이터셋

| 데이터셋 | 취득 경로와 사용 조건 |
|---|---|
| ImageNet-1K | [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k)는 비상업적 연구·교육 목적으로 이용한다. 공동 연구자가 접근하기 전에 해당 약관에 동의해야 한다. |
| COCO val2017 | [COCO 이용 조건](https://cocodataset.org/dataset/termsofuse.htm)에 따르면 주석은 CC BY 4.0이다. 각 사진의 저작권 및 Flickr 이용 조건은 별도다. |
| COCO128 | [준비 스크립트](../../framework/datasets/prepare_coco128.py)는 [Ultralytics YOLOv5 릴리스](https://github.com/ultralytics/yolov5/releases/tag/v1.0)에서 `coco128.zip`을 받는다. [COCO128 설명](https://docs.ultralytics.com/datasets/detect/coco128), ZIP의 고지, 원본 사진 및 변환된 라벨의 조건을 각각 확인한다. ZIP 전체의 재배포 조건은 미확인이다. |
| SQuAD | BERT는 [SQuAD v1.1](https://huggingface.co/datasets/rajpurkar/squad), Llama는 [SQuAD v2.0](https://rajpurkar.github.io/SQuAD-explorer/)의 검증 자료를 사용한다. 데이터 라이선스는 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)이다. [평가 코드 저장소의 MIT](https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/eee5fdbf62f8613a7812b03419e6b29617b74fd1/LICENSE)와 구분한다. |
| ETTh1 | [ETDataset](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/LICENSE)은 [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/)이다. 출처를 표시하고, 정규화·윈도 분할한 배열이 변형물에 해당하는지 확인한다. 변형물은 별도 허가 없이 공유하지 않는다. |
| SST-2·CIFAR-10 | [GLUE의 SST-2](https://huggingface.co/datasets/nyu-mll/glue)와 [CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10)은 각각의 원본과 공급본에 대한 재배포 조건이 미확인이다. |

## 배포 전 확인

1. 모델과 데이터별로 공급처, 저장소 ID, 판본, 파일 해시, 적용 약관, 변경 사항을 기록한다. 인증 토큰과 접근이 제한된 계약서는 공개 기록에서 제외한다.
2. ONNX·TensorRT 엔진과 HEF·DXNN·MXQ·FXB·RBLN 파일은 원본 모델의 조건과 컴파일러·공급자의 배포 조건을 함께 확인한다. 벤더가 미리 컴파일한 파일은 해당 배포본의 약관을 따른다.
3. 소스 저장소, 컨테이너 이미지, 웹 다운로드, 릴리스 압축물에 가중치·토크나이저·전처리 캐시·교정 데이터가 들어가는지 확인한다. 공유 권한이 확인되지 않으면 자료를 제외하고 공식 취득 절차만 안내한다.
4. 배포가 허용된 자료에는 해당 판본의 라이선스와 요구되는 저작권·출처·변경 표시를 함께 제공한다.
