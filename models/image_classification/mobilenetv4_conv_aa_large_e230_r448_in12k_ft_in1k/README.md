[한국어](README.ko.md)

# mobilenetv4_conv_aa_large_e230_r448_in12k_ft_in1k

- Task: Image classification
- Target device: `aries-rb`
- Source model: [timm mobilenetv4_conv_aa_large_e230_r448_in12k_ft_in1k](https://github.com/huggingface/pytorch-image-models) (license Code Apache-2.0 (timm); checkpoint card declares apache-2.0 (see license_findings))
- Checkpoint: <https://huggingface.co/timm/mobilenetv4_conv_aa_large.e230_r448_in12k_ft_in1k/tree/142e61504d50e26f973e0cdd96337b81e40b440a>

The checkpoint and the dataset are not included; each keeps its provider's terms.

## Expected result

| | Result | Conditions | Model Download |
| --- | --- | --- | --- |
| Mobilint recorded, float (ONNX) | Top-1 0.84984, Top-5 0.97298 | ImageNet-1k validation, 50,000 images, ONNX | — |
| Reproduced with this folder, NPU (MXQ) | - | not reproduced yet | — |


## Reproduce: from compile to evaluation

Needs Python 3.10, `qbcompiler` and `qbruntime` from the Mobilint SDK, and an attached NPU. For reproduction, use the recorded image digest unchanged. For new work, read the [published tags](https://hub.docker.com/r/mobilint/qbcompiler/tags) of `mobilint/qbcompiler` and choose the most recently published stable tag runnable by the hosts for the requested mode (GPU `-cuda...`, CPU `-cpu-...`), never exceeding the GPU CUDA ceiling. Independently install the selected qbcompiler wheel and record both the actual image tag/digest and wheel version. Never invent a tag or write `:latest`; stop on incomplete listings or network or registry errors. Past results stay valid as recorded.
The Dataset code is in this repository's [`datasets/imagenet`](../../../datasets/imagenet/).

### Calibration data

This Model calibrates on **1,000 ImageNet-1k training images**. The required files are listed in `calibration_spec.json`.

1. Download the ImageNet-1k source the `imagenet/train/class-balanced-1000-seed0-v2` Set was selected from (https://huggingface.co/datasets/ILSVRC/imagenet-1k/tree/49e2ee26f3810fb5a7536bbf732a7b07389a47b5/data). Keep the format the Dataset defines. Example: `/path/to/imagenet-train-source/train-00042-of-00294.parquet`
2. Pass that folder as `--source` in the command below. Example: `/path/to/imagenet-train-source`
`prepare_calibration.py` reads the Set's samples with the Dataset's `calibration_sample_reader.py` and verifies every SHA-256.

### Commands

```bash
python -m pip install -r requirements.txt
python compile.py --preflight
python export.py
python prepare_calibration.py --source /path/to/imagenet-train-source
python compile.py
python ../../../datasets/imagenet/prepare.py --dataset-dir /path/to/imagenet
python evaluate.py --data-path /path/to/imagenet/eval
```

By default, aries and aries-rb compile all execution plans (Single, Multi, Global4, and Global8). Pass `--inference-scheme single` to build an artifact with only the single plan.

`qbcompiler` pins its own torch; if `export.py` needs a newer torch, run the export alone in
a separate environment. `evaluate.py` writes `artifacts/evaluation/result.json` and shows
the difference: `--framework mxq` (the default) compares against Mobilint's internally
recorded NPU result stored in `model_contract.json` (the reference the published
reproduction was accepted against, within the stated tolerance), and `--framework onnx`
against the float result above. `--limit N` checks the setup on the first N
images only. `evaluate.py` refuses to overwrite an earlier result unless `--force` is
passed. `inference.py` overwrites existing output files with the same name and does not
support `--force`.

## Single-image inference

```bash
python inference.py --source /path/to/image.jpg --framework mxq
python inference.py --source /path/to/image.jpg --framework onnx
```

## Synchronous and asynchronous image streams

```bash
python inference_sync.py --source /path/to/images --core-mode multi
python inference_async.py --source /path/to/images --core-mode multi --queue-depth 4
```

Both versions load the model once and prefetch a bounded number of preprocessed images.
The asynchronous version uses qbruntime's `infer_async` and completion futures, preserving
input order. Tune preprocessing with `--preprocess-workers`; add `--save-outputs` to save
per-image raw outputs and task summaries. By default, output files are omitted for
throughput measurement. Timing includes preprocessing and inference (plus postprocessing
and writes when enabled), excluding model loading. Compare the same images with `--limit`
and `--repeat`; asynchronous execution is not guaranteed to be faster for every workload.

Every script accepts `--help`.
