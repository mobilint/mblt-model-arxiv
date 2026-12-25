[English](README.md)

# mobilenetv4_conv_aa_large_e230_r448_in12k_ft_in1k

- 작업: 이미지 분류
- 대상 장치: `aries-rb`
- 원본 모델: [timm mobilenetv4_conv_aa_large_e230_r448_in12k_ft_in1k](https://github.com/huggingface/pytorch-image-models) (라이선스 Code Apache-2.0 (timm); checkpoint card declares apache-2.0 (see license_findings))
- Checkpoint: <https://huggingface.co/timm/mobilenetv4_conv_aa_large.e230_r448_in12k_ft_in1k/tree/142e61504d50e26f973e0cdd96337b81e40b440a>

checkpoint와 데이터셋은 포함되어 있지 않으며, 각각 원 제공처의 이용 조건을 따릅니다.

## 기대 결과

| | 결과 | 조건 | Model 다운로드 |
| --- | --- | --- | --- |
| Mobilint 기록, float (ONNX) | Top-1 0.84984, Top-5 0.97298 | ImageNet-1k 검증 50,000장, ONNX | — |
| 이 폴더로 재현, NPU (MXQ) | - | 아직 재현하지 않음 | — |


## 재현: compile부터 평가까지

Python 3.10, Mobilint SDK의 `qbcompiler`, `qbruntime`, 연결된 NPU가 필요합니다. 재현은 기록된 image digest를 그대로 사용하세요. 새 작업은 `mobilint/qbcompiler`의 [게시된 tag 목록](https://hub.docker.com/r/mobilint/qbcompiler/tags)에서 요청 mode(GPU `-cuda...`, CPU `-cpu-...`)의 호스트가 실행할 수 있는 가장 최근 게시 stable tag를 고르세요. GPU는 CUDA 상한을 넘지 않아야 합니다. qbcompiler wheel은 image와 별개로 선택한 버전을 설치하고, 실제 tag와 digest 및 wheel 버전을 모두 기록하세요. tag를 만들거나 `:latest`를 쓰지 마세요. 목록이 불완전하거나 네트워크나 registry 오류에서는 중단하세요. 과거 결과는 기록 그대로 유효합니다. Dataset
코드는 이 repository의 [`datasets/imagenet`](../../../datasets/imagenet/)에 있습니다.

### Calibration 데이터

이 Model은 ImageNet-1k **학습(train) 이미지 1,000장**으로 calibration합니다. 필요한 파일 목록은 `calibration_spec.json`에 있습니다.

1. `imagenet/train/class-balanced-1000-seed0-v2` Set을 고른 ImageNet-1k 원본 (https://huggingface.co/datasets/ILSVRC/imagenet-1k/tree/49e2ee26f3810fb5a7536bbf732a7b07389a47b5/data)을 받으세요. 형식은 Dataset이 정한 그대로 둡니다. 예: `/path/to/imagenet-train-source/train-00042-of-00294.parquet`
2. 아래 명령의 `--source`에 그 폴더를 넣으세요. 예: `/path/to/imagenet-train-source`
`prepare_calibration.py`는 Dataset의 `calibration_sample_reader.py`로 Set의 sample을 읽고 SHA-256을 모두 검증합니다.

### 명령

```bash
python -m pip install -r requirements.txt
python compile.py --preflight
python export.py
python prepare_calibration.py --source /path/to/imagenet-train-source
python compile.py
python ../../../datasets/imagenet/prepare.py --dataset-dir /path/to/imagenet
python evaluate.py --data-path /path/to/imagenet/eval
```

기본적으로 aries와 aries-rb는 Single, Multi, Global4, Global8 실행 계획을 모두 컴파일합니다. 단일 계획만 필요한 artifact를 만들려면
`--inference-scheme single`을 지정하세요.

`qbcompiler`는 자체 torch 버전을 고정합니다. `export.py`에 더 새로운 torch가 필요하면 export만
별도 환경에서 실행하세요. `evaluate.py`는 결과를 `artifacts/evaluation/result.json`에 쓰고
차이를 보여 줍니다. `--framework mxq`(기본값)는 `model_contract.json`에 저장된 Mobilint의
내부 NPU 기록값(게시된 재현 결과가 명시된 허용 오차 안에서 수용된 기준값)과 비교하며,
`--framework onnx`는 위 float 결과와 비교합니다. `--limit N`은 처음 N장으로 설정만 확인합니다.
`evaluate.py`는 `--force` 없이는 이전 결과를 덮어쓰지 않습니다.
`inference.py`는 같은 이름의 기존 출력 파일을 덮어쓰며 `--force` 옵션을 지원하지 않습니다.

## 이미지 한 장 추론

```bash
python inference.py --source /path/to/image.jpg --framework mxq
python inference.py --source /path/to/image.jpg --framework onnx
```

## 동기·비동기 연속 추론

```bash
python inference_sync.py --source /path/to/images --core-mode multi
python inference_async.py --source /path/to/images --core-mode multi --queue-depth 4
```

두 버전은 모델을 한 번 로드하고 제한된 수의 이미지를 미리 전처리합니다. 비동기 버전은
qbruntime의 `infer_async`와 완료 future를 사용하며 입력 순서를 유지합니다.
`--preprocess-workers`로 전처리 병렬 수를 조절하고, `--save-outputs`로 이미지별 원시 출력과
해석 결과를 저장합니다. 기본값은 파일 저장 없이 처리량을 측정합니다. 처리량에는 전처리와
추론(출력 저장을 선택하면 후처리·저장도)이 포함되며 모델 로드는 제외됩니다.
`--limit`과 `--repeat`로 같은 입력에서 비교하세요. 비동기 버전이 항상 빠르지는 않습니다.

모든 script는 `--help`를 지원합니다.
