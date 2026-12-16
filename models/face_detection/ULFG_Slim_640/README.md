[한국어](README.ko.md)

# ULFG_Slim_640

- Task: face_detection
- Target device: `aries-rb`
- Source model: [linzaer ULFG-Slim-640](https://github.com/linzaer/ultra-light-fast-generic-face-detector-1mb) (license MIT)
- Checkpoint: <https://github.com/linzaer/ultra-light-fast-generic-face-detector-1mb/tree/dffdddda9794a50607cba8f318507a28c1c27cab>

The checkpoint and the dataset are not included; each keeps its provider's terms.

## Expected result

| | Result | Conditions | Model Download |
| --- | --- | --- | --- |
| Mobilint recorded, float (ONNX) | hard_ap 0.50219, easy_ap 0.84592, medium_ap 0.80237 | WIDER FACE validation, 3,226 images, ONNX | — |
| Reproduced with this folder, NPU (MXQ) | - | not reproduced yet | — |


## Reproduce: from compile to evaluation

Needs Python 3.10, `qbcompiler` and `qbruntime` from the Mobilint SDK, and an attached NPU. For reproduction, use the recorded image digest unchanged. For new work, read the [published tags](https://hub.docker.com/r/mobilint/qbcompiler/tags) of `mobilint/qbcompiler` and choose the most recently published stable tag runnable by the hosts for the requested mode (GPU `-cuda...`, CPU `-cpu-...`), never exceeding the GPU CUDA ceiling. Independently install the selected qbcompiler wheel and record both the actual image tag/digest and wheel version. Never invent a tag or write `:latest`; stop on incomplete listings or network or registry errors. Past results stay valid as recorded.
The Dataset code is in this repository's [`datasets/widerface`](../../../datasets/widerface/).

### Calibration data

This Model calibrates on **128 WIDER FACE training images**. The required files are listed in `calibration_spec.json`.

1. Download the WIDER FACE source the `widerface/train/seed0-128` Set was selected from. Keep the format the Dataset defines. Example: `/path/to/widerface-train-source/WIDER_train/images/33--Running/33_Running_Running_33_593.jpg`
2. Pass that folder as `--source` in the command below. Example: `/path/to/widerface-train-source`
`prepare_calibration.py` reads the Set's samples with the Dataset's `calibration_sample_reader.py` and verifies every SHA-256.

### Commands

```bash
python -m pip install -r requirements.txt
python -m pip install -r ../../../datasets/widerface/requirements.txt
python compile.py --preflight
python export.py
python prepare_calibration.py --source /path/to/widerface-train-source
python compile.py
python ../../../datasets/widerface/prepare.py --dataset-dir /path/to/widerface
python evaluate.py --data-path /path/to/widerface/eval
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
