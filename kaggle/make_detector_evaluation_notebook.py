"""Build the Kaggle notebook that evaluates an interrupted YOLO training run."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DESTINATION = ROOT / "evaluate_saved_detector.ipynb"


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


cells = [
    markdown("""# Evaluate the saved YOLO11s fire detector

This notebook evaluates the `best.pt` checkpoint preserved from the interrupted
42-epoch YOLO11s run. It does **not** train either model again. It uses the same
prepared D-Fire validation and held-out test splits as the completion notebook,
selects an operational confidence threshold on validation data, and evaluates the
checkpoint once on test data.

Attach three private Kaggle datasets before running:

1. the D-Fire archive used by the training notebook;
2. `fire_project_code.zip`; and
3. a checkpoint dataset containing the downloaded file renamed from `best.zip`
   to `best.pt`. Include `results.txt` and `args.txt` in that dataset when possible.

Use one T4 GPU or T4 x2, enable Internet, then choose **Save Version → Save & Run All**.
"""),
    code("""from pathlib import Path
import csv
import json
import shutil
import subprocess
import sys

INPUT = Path('/kaggle/input')
OUTPUT = Path('/kaggle/working/fire_detector_evaluation')
PREPARED = Path('/tmp/fire_final_prepared')
OUTPUT.mkdir(parents=True, exist_ok=True)

data_roots = sorted(p for p in INPUT.rglob('dfire_yolo')
                    if p.is_dir() and all((p / split / 'images').is_dir()
                                          for split in ('train', 'val', 'test')))
code_roots = sorted(p.parents[1] for p in INPUT.rglob('run_training.py')
                    if p.parent.name == 'kaggle' and (p.parents[1] / 'requirements.txt').is_file())
checkpoint_candidates = sorted(INPUT.rglob('best.pt'))

if len(data_roots) != 1 or len(code_roots) != 1:
    raise RuntimeError(f'Expected one D-Fire dataset and one code bundle; '
                       f'found data={data_roots}, code={code_roots}')
if len(checkpoint_candidates) != 1:
    raise RuntimeError('Expected exactly one attached best.pt checkpoint. Rename best.zip '
                       f'to best.pt before uploading. Found: {checkpoint_candidates}')

DATA_ROOT, CODE_ROOT = data_roots[0], code_roots[0]
SOURCE_CHECKPOINT = checkpoint_candidates[0]
sys.path.insert(0, str(CODE_ROOT))
print('Data:', DATA_ROOT)
print('Code:', CODE_ROOT)
print('Saved checkpoint:', SOURCE_CHECKPOINT)
print('Output:', OUTPUT)
"""),
    code("""subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-input',
                '-r', str(CODE_ROOT / 'requirements.txt')], check=True)

import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO

print('PyTorch:', torch.__version__)
print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
"""),
    markdown("""## Prepare the identical D-Fire split

Preparation validates the supplied labels and generates a one-class fire detector
dataset. The original train, validation, and test membership is preserved. The test
split is not used for threshold selection.
"""),
    code("""from fire_project.data import prepare

SEED = 42
IMAGE_SIZE = 768
if not PREPARED.exists():
    summary = prepare(DATA_ROOT, PREPARED, seed=SEED, repair_invalid_boxes=True)
else:
    summary = json.loads((PREPARED / 'summary.json').read_text())

expected = {'train': 15499, 'val': 1722, 'test': 4306}
actual = {split: summary['splits'][split]['total'] for split in expected}
if actual != expected:
    raise RuntimeError(f'Unexpected D-Fire split sizes: {actual}')
print(json.dumps(summary['splits'], indent=2))
"""),
    markdown("""## Load the preserved best checkpoint and training history

Kaggle downloaded the checkpoint with a `.zip` name because modern PyTorch
checkpoints use a ZIP container internally. Renaming it to `.pt` preserves its bytes.
The checkpoint is copied into the final output and loaded before evaluation.
"""),
    code("""checkpoint_dir = OUTPUT / 'detector_yolo11s_768' / 'train' / 'weights'
checkpoint_dir.mkdir(parents=True, exist_ok=True)
detector_checkpoint = checkpoint_dir / 'best.pt'
shutil.copy2(SOURCE_CHECKPOINT, detector_checkpoint)

model = YOLO(str(detector_checkpoint))
checkpoint_epoch = model.ckpt.get('epoch') if isinstance(model.ckpt, dict) else None
print('Checkpoint loaded:', detector_checkpoint)
print('Stored checkpoint epoch (zero-indexed):', checkpoint_epoch)

# Preserve and plot the partial 42-epoch training record when it was attached.
result_candidates = sorted(INPUT.rglob('results.txt')) + sorted(INPUT.rglob('results.csv'))
args_candidates = sorted(INPUT.rglob('args.txt')) + sorted(INPUT.rglob('args.yaml'))
history_source = next((p for p in result_candidates if p != SOURCE_CHECKPOINT), None)
args_source = args_candidates[0] if args_candidates else None
training_dir = OUTPUT / 'training_record'
training_dir.mkdir(parents=True, exist_ok=True)

if history_source:
    history_destination = training_dir / 'results.csv'
    shutil.copy2(history_source, history_destination)
    with history_destination.open(newline='') as file:
        history = list(csv.DictReader(file))
    epochs = [int(row['epoch']) for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, [float(row['train/box_loss']) for row in history], label='Box')
    axes[0].plot(epochs, [float(row['train/cls_loss']) for row in history], label='Class')
    axes[0].plot(epochs, [float(row['train/dfl_loss']) for row in history], label='DFL')
    axes[0].set(xlabel='Epoch', ylabel='Training loss', title='Detector training losses')
    axes[0].legend()
    axes[1].plot(epochs, [float(row['metrics/mAP50(B)']) for row in history], label='mAP@0.5')
    axes[1].plot(epochs, [float(row['metrics/mAP50-95(B)']) for row in history], label='mAP@0.5:0.95')
    axes[1].plot(epochs, [float(row['metrics/recall(B)']) for row in history], label='Recall')
    axes[1].set(xlabel='Epoch', ylabel='Validation score', title='Validation metrics', ylim=(0, 1))
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(training_dir / 'detector_training_curves.png', dpi=180)
    plt.close(figure)
    print('Completed training epochs:', len(history))
else:
    print('Training history was not attached; evaluation can still proceed.')
if args_source:
    shutil.copy2(args_source, training_dir / 'args.txt')
"""),
    markdown("""## Validation threshold selection and final test evaluation

The confidence threshold is selected using validation F2, which emphasizes recall.
The selected checkpoint and threshold are then evaluated on the untouched test split.
Standard YOLO mAP is reported independently of the operational threshold sweep.
"""),
    code("""from fire_project.analysis import detector_threshold_sweep
from fire_project.detector import evaluate as evaluate_detector

analysis_dir = OUTPUT / 'detector_analysis'
selected_threshold = detector_threshold_sweep(
    PREPARED / 'data.yaml', detector_checkpoint, analysis_dir,
    thresholds=(0.10, 0.25, 0.40), imgsz=IMAGE_SIZE, device='0')
confidence = float(selected_threshold['threshold'])
print('Selected validation threshold:', json.dumps(selected_threshold, indent=2))

test_metrics = evaluate_detector(
    PREPARED / 'data.yaml', detector_checkpoint,
    analysis_dir / 'test_metrics.json', imgsz=IMAGE_SIZE, device='0')
print('Final held-out test metrics:', json.dumps(test_metrics, indent=2))
"""),
    markdown("""## Qualitative results, failure cases, and speed

Predictions are grouped into true positives, true negatives, false positives, and
false negatives. The speed benchmark measures end-to-end single-image inference on
one T4 after warm-up.
"""),
    code("""from fire_project.analysis import benchmark_detector, detector_examples
import gc

with (PREPARED / 'manifest.csv').open(newline='') as file:
    test_rows = [row for row in csv.DictReader(file) if row['split'] == 'test']
test_images = [Path(row['image']) for row in test_rows]

gc.collect()
torch.cuda.empty_cache()
example_summary = detector_examples(
    PREPARED / 'manifest.csv', detector_checkpoint,
    OUTPUT / 'figures' / 'detector_examples', confidence,
    imgsz=IMAGE_SIZE, device='0', batch_size=8)
print('Detector image outcomes:', json.dumps(example_summary, indent=2))

gc.collect()
torch.cuda.empty_cache()
speed = benchmark_detector(
    detector_checkpoint, test_images, analysis_dir / 'speed.json', confidence,
    imgsz=IMAGE_SIZE, device='0')
print('Detector speed:', json.dumps(speed, indent=2))
"""),
    markdown("""## Constructed video demonstration

This demonstration alternates held-out fire and non-fire test images. It demonstrates
the inference pipeline but is explicitly recorded as constructed imagery rather than
real temporal footage.
"""),
    code("""import cv2

video_source = OUTPUT / 'constructed_test_sequence.mp4'
fire_images = [Path(row['image']) for row in test_rows if int(row['fire']) == 1][:45]
no_fire_images = [Path(row['image']) for row in test_rows if int(row['fire']) == 0][:45]
selected_images = [image for pair in zip(fire_images, no_fire_images) for image in pair]
first = cv2.imread(str(selected_images[0]))
height, width = first.shape[:2]
writer = cv2.VideoWriter(str(video_source), cv2.VideoWriter_fourcc(*'mp4v'), 15.0, (width, height))
for image_path in selected_images:
    frame = cv2.resize(cv2.imread(str(image_path)), (width, height))
    for _ in range(3):
        writer.write(frame)
writer.release()

video_output = OUTPUT / 'video_predictions'
model.predict(source=str(video_source), conf=confidence, imgsz=IMAGE_SIZE, device='0',
              save=True, project=str(video_output), name='annotated', exist_ok=True, verbose=False)
provenance = 'Constructed from held-out D-Fire test images; not real temporal footage.'
(video_output / 'provenance.txt').write_text(provenance + '\\n')
print(provenance)
print('Annotated video directory:', video_output / 'annotated')
"""),
    markdown("""## Export final artifacts

Download `fire_detector_evaluation.zip` after the saved run finishes. It contains the
checkpoint, test metrics, threshold analysis, training curves, prediction examples,
speed benchmark, and video demonstration.
"""),
    code("""inventory = []
for path in sorted(OUTPUT.rglob('*')):
    if path.is_file():
        inventory.append({'path': str(path.relative_to(OUTPUT)), 'bytes': path.stat().st_size})
(OUTPUT / 'artifact_inventory.json').write_text(json.dumps(inventory, indent=2) + '\\n')

archive = shutil.make_archive('/kaggle/working/fire_detector_evaluation', 'zip', OUTPUT)
print('Created:', archive)
print('Files:', len(inventory))
print('Total output size:', f"{sum(item['bytes'] for item in inventory) / 1e6:.1f} MB")
for item in inventory:
    if item['path'].endswith(('.json', '.csv', '.png', '.mp4', '.pt')):
        print(item['path'], f"({item['bytes']:,} bytes)")
"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
DESTINATION.write_text(json.dumps(notebook, indent=1) + "\n")
print(f"Wrote {DESTINATION}")
