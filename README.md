# Fire and Flame Detection in Images

This repository contains the complete source code and project artifacts for a
two-stage visible-fire monitoring study on the D-Fire dataset. An
ImageNet-pretrained ResNet18 classifies an image as fire or no fire, and a
pretrained YOLO11 detector localizes visible flame regions. Both networks are
fine-tuned on fire-specific targets derived from the supplied D-Fire splits.

The trained ResNet18 classifier, YOLO11n baseline, and final YOLO11s detector
are included. The final detector also has a self-contained video demonstration.
No third-party source code or full dataset copy is stored in this repository;
PyTorch, Torchvision, Ultralytics, and the other dependencies are installed from
their standard packages.

## Results

All reported values use the held-out D-Fire test split of 4,306 images. Model
selection and confidence-threshold selection use validation data only.

| Task and model | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| ResNet18 classifier | 89.83% | 96.68% | 93.13% | -- | -- |
| YOLO11n baseline | 65.83% | 56.39% | -- | 63.33% | 32.58% |
| YOLO11s final detector | 66.80% | 65.91% | -- | 70.75% | 37.93% |

The classifier also achieved 96.31% accuracy and 98.81% ROC-AUC. The final
YOLO11s detector ran at 50.91 frames/s on one Tesla T4 at 768-pixel input.
Detailed machine-readable records are in [`results/`](results/).

## Repository structure

```text
fire_project/        Core data, training, evaluation, analysis, and inference code
notebooks/           Kaggle notebooks for baselines, final experiments, evaluation, and demo
scripts/             Command-line experiment runners and notebook/build utilities
demo/                Three trained models, example video, expected output, and demo runner
results/             Final metrics, threshold sweep, training history, and runtime record
tests/               Unit tests for data preparation, analysis, and detector path handling
docs/                Proposal, milestone, final report, presentation, and supplementary material
requirements.txt     Runtime and experiment dependencies
```

## Environment setup

Python 3.10 or newer is recommended. A CUDA-capable GPU is strongly recommended
for training, although the demonstration can run on CPU at lower speed.

For a GPU installation, install the PyTorch build appropriate for the local
CUDA version first, following the [official PyTorch installation
guide](https://pytorch.org/get-started/locally/). Then install the project
dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify the source tree with:

```bash
python -m unittest discover -s tests -v
python -m fire_project --help
```

Build the complete source-code submission archive with:

```bash
python scripts/build_source_submission.py
```

The resulting `deliverables/2 - Source Code - Fire and Flame Detection.zip`
contains the implementation, notebooks, tests, compact result records, three
trained models, demonstration input and expected output, and a SHA-256 manifest. The
proposal, reports, supplementary archive, and presentation remain separate
course deliverables under `docs/`.

## Run the included demonstration

The repository includes all three trained checkpoints. The final 56.96 MB
YOLO11s checkpoint is accompanied by a constructed video made from held-out
D-Fire test images and the annotated output produced by that checkpoint. The
ResNet18 classifier has a separate held-out example image and saved prediction.
Run the classifier demonstration with:

```bash
python demo/run_classifier_demo.py
```

It verifies and loads the included ResNet18 checkpoint, applies the saved
validation threshold, and writes a JSON fire probability and decision. Run the
detector demonstration with:

```bash
python demo/run_demo.py
```

The command verifies the checkpoint checksum, loads it with Ultralytics, and
saves predictions under `demo/outputs/predictions/`. A GPU can be selected
explicitly with `--device 0`; CPU inference uses `--device cpu`.

The included video alternates fire-positive and fire-negative still images. It
demonstrates loading the trained model and frame-by-frame inference, but it is
not natural continuous footage and is not evidence of temporal generalization.
See [`demo/README.md`](demo/README.md) for all options.

## Dataset

The project uses [D-Fire](https://github.com/gaia-solutions-on-demand/DFireDataset),
which contains 21,527 images with YOLO-format fire and smoke annotations. The
archive used for the experiments is also available through the public
[Fire-ULM D-Fire mirror](https://huggingface.co/datasets/Stevebirth/fire-ulm-dfire).
The dataset is not redistributed here.

The expected supplied-split layout is:

```text
dfire_yolo/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

D-Fire uses class `0` for smoke and class `1` for fire in the archive used by
this project. Data preparation validates every annotation, retains only fire
boxes for detection, treats smoke-only images as negative fire examples, and
preserves the supplied train/validation/test membership:

```bash
python -m fire_project prepare \
  --source /path/to/dfire_yolo \
  --output data/prepared \
  --repair-invalid-boxes
```

The derived data uses symlinks to avoid duplicating the images, so the source
archive must remain available while training or evaluating.

## Training and evaluation

Train and evaluate the ResNet18 classifier:

```bash
python -m fire_project train-classifier \
  --manifest data/prepared/manifest.csv \
  --output runs/classifier \
  --epochs 10 --batch-size 32 --learning-rate 0.0001 \
  --image-size 224 --augmentation basic

python -m fire_project eval-classifier \
  --manifest data/prepared/manifest.csv \
  --checkpoint runs/classifier/best.pt \
  --output runs/classifier/test_metrics.json
```

Train and evaluate the final detector configuration:

```bash
python -m fire_project train-detector \
  --data data/prepared/data.yaml \
  --output runs/detector_yolo11s_768 \
  --model yolo11s.pt --epochs 60 --imgsz 768 --batch 16 \
  --seed 42 --device 0,1

python -m fire_project eval-detector \
  --data data/prepared/data.yaml \
  --checkpoint runs/detector_yolo11s_768/train/weights/best.pt \
  --output runs/detector_yolo11s_768/test_metrics.json \
  --imgsz 768 --device 0
```

The final detector run was configured for at most 60 epochs and stopped after
42 completed epochs because of the project schedule. Ultralytics had already
saved the validation-best checkpoint. The exact training configuration and
partial history are retained in [`results/detector/`](results/detector/).

## Notebooks

The notebooks are ordered by purpose:

1. [`01_baseline_training.ipynb`](notebooks/01_baseline_training.ipynb) trains
   the ResNet18 and YOLO11n baselines.
2. [`02_final_experiments.ipynb`](notebooks/02_final_experiments.ipynb) runs the
   classifier comparisons, full YOLO11s fine-tuning, threshold analysis,
   Grad-CAM, qualitative analysis, runtime benchmark, and video demonstration.
3. [`03_evaluate_saved_detector.ipynb`](notebooks/03_evaluate_saved_detector.ipynb)
   evaluates the preserved final detector without retraining it.
4. [`04_detector_demo.ipynb`](notebooks/04_detector_demo.ipynb) loads the model
   included in this repository and runs the demonstration video.

Kaggle attachment and accelerator instructions are documented in
[`notebooks/README.md`](notebooks/README.md).

## Evaluation protocol

- Checkpoints are selected using validation performance.
- The classifier decision threshold maximizes validation F2, emphasizing fire
  recall, and is then fixed for test evaluation.
- The detector operating confidence is selected from validation data. Standard
  mAP is computed by the evaluator's confidence sweep and is separate from the
  displayed-box threshold.
- Detection reports precision, recall, mAP@0.5, and mAP@0.5:0.95. Image-level
  detector accuracy is supplementary because it does not measure box quality.
- Smoke-only images are negatives for this fire-specific project.

## Project documents

The proposal, milestone, six-page CVPR-style final report, supplementary
archive, and presentation are organized under [`docs/`](docs/). The final
report source is included for reproducibility.

## Scope and limitations

The supplied benchmark can contain related surveillance frames across splits,
and the final detector comparison changes capacity, resolution, and training
duration together. The project evaluates still images and a constructed
frame-by-frame demonstration rather than continuous unseen video. These models
are research baselines and are not validated emergency alarm systems.
