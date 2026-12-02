"""Build the single Kaggle notebook that completes the promised experiments."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DESTINATION = ROOT / "notebooks" / "02_final_experiments.ipynb"


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source.splitlines(keepends=True)}


CELLS = [
    markdown("""# Final fire and flame detection experiments

This notebook completes the experiments promised in the proposal with one reproducible Kaggle run.
It preserves the supplied D-Fire train/validation/test split, compares three ResNet18 transfer-learning
settings, fully fine-tunes a pretrained YOLO11s detector, selects confidence thresholds on validation,
and evaluates only the selected models on test. It also creates the classifier plots, Grad-CAM,
detection examples, a video demonstration, and a T4 inference-speed measurement.

Attach the D-Fire archive and the regenerated project code bundle. Select **GPU T4 x2**, turn
**Internet on**, and use **Save Version → Save & Run All**. Smoke detection remains the optional
extension from the proposal and is outside this run.
"""),
    code("""from pathlib import Path
import json
import os
import shutil
import subprocess
import sys

INPUT = Path('/kaggle/input')
OUTPUT = Path('/kaggle/working/fire_final')
PREPARED = Path('/tmp/fire_final_prepared')
OUTPUT.mkdir(parents=True, exist_ok=True)

data_roots = sorted(p for p in INPUT.rglob('dfire_yolo')
                    if p.is_dir() and all((p / split / 'images').is_dir()
                                          for split in ('train', 'val', 'test')))
code_roots = sorted(p.parent for p in INPUT.rglob('requirements.txt')
                    if (p.parent / 'fire_project').is_dir())
if len(data_roots) != 1 or len(code_roots) != 1:
    raise RuntimeError(f'Expected one D-Fire dataset and one code bundle; '
                       f'found data={data_roots}, code={code_roots}')
DATA_ROOT, CODE_ROOT = data_roots[0], code_roots[0]
sys.path.insert(0, str(CODE_ROOT))
print('Data:', DATA_ROOT)
print('Code:', CODE_ROOT)
print('Output:', OUTPUT)
"""),
    code("""subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-input',
                '-r', str(CODE_ROOT / 'requirements.txt')], check=True)

import torch
from torchvision import models

if not torch.cuda.is_available():
    raise RuntimeError('Enable a Kaggle GPU accelerator before running this notebook.')
print('PyTorch:', torch.__version__)
print('GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
if torch.cuda.device_count() < 2:
    raise RuntimeError('This run is configured for Kaggle GPU T4 x2.')

# Cache pretrained classifier weights before the experiments.
models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
"""),
    markdown("""## Run configuration

Completed stages are skipped when their checkpoints already exist. The default run performs the
minimum controlled classifier comparison and one serious detector improvement experiment.
YOLO11s starts from pretrained weights and all of its layers are fine-tuned.
"""),
    code("""RUN_SPLIT_AUDIT = True
RUN_CLASSIFIER_EXPERIMENTS = True
RUN_CLASSIFIER_ANALYSIS = True
RUN_DETECTOR_TRAINING = True
RUN_DETECTOR_ANALYSIS = True
RUN_VIDEO_DEMO = True

CLASSIFIER_EPOCHS = 10
CLASSIFIER_BATCH = 32
DETECTOR_MODEL = 'yolo11s.pt'
DETECTOR_EPOCHS = 60
DETECTOR_IMAGE_SIZE = 768
DETECTOR_BATCH = 16
DETECTOR_DEVICES = '0,1'
SEED = 42

CONFIG = {name: value for name, value in list(globals().items())
          if name.startswith(('RUN_', 'CLASSIFIER_', 'DETECTOR_', 'SEED'))}
(OUTPUT / 'experiment_config.json').write_text(json.dumps(CONFIG, indent=2, default=str) + '\\n')
CONFIG
"""),
    markdown("""## Prepare D-Fire and audit split integrity

Preparation validates every YOLO label, keeps only fire boxes for detection, preserves supplied
splits, and logs repaired boxes. The audit reports exact file matches and identical perceptual hashes
across splits; its limitation is recorded in the resulting JSON.
"""),
    code("""from fire_project.data import prepare
from fire_project.analysis import audit_split_duplicates

if not PREPARED.exists():
    summary = prepare(DATA_ROOT, PREPARED, seed=SEED, repair_invalid_boxes=True)
else:
    summary = json.loads((PREPARED / 'summary.json').read_text())
expected = {'train': 15499, 'val': 1722, 'test': 4306}
actual = {split: summary['splits'][split]['total'] for split in expected}
if actual != expected:
    raise RuntimeError(f'Unexpected D-Fire split sizes: {actual}')
print(json.dumps(summary['splits'], indent=2))

if RUN_SPLIT_AUDIT:
    audit = audit_split_duplicates(PREPARED / 'manifest.csv', OUTPUT / 'split_audit.json')
    print({key: audit[key] for key in ('images_checked', 'exact_cross_split_groups',
                                       'perceptual_cross_split_groups')})
"""),
    markdown("""## Classifier comparison and final evaluation

The comparison isolates three useful transfer-learning choices: full fine-tuning with the original
augmentation, a frozen ImageNet backbone, and full fine-tuning with stronger augmentation. The best
checkpoint and its probability threshold are selected by validation F2. Only that selected classifier
is evaluated on the test split.
"""),
    code("""from fire_project.classifier import evaluate as evaluate_classifier
from fire_project.classifier import train as train_classifier

classifier_root = OUTPUT / 'classifier'
experiments = {
    'baseline_full_basic': dict(learning_rate=1e-4, augmentation='basic', freeze_backbone=False),
    'frozen_backbone': dict(learning_rate=1e-3, augmentation='basic', freeze_backbone=True),
    'full_strong_augmentation': dict(learning_rate=1e-4, augmentation='strong', freeze_backbone=False),
}
validation_results = {}
for name, settings in experiments.items():
    destination = classifier_root / name
    metrics_path = destination / 'validation_metrics.json'
    if RUN_CLASSIFIER_EXPERIMENTS and not (destination / 'best.pt').exists():
        print(f'\\nTraining classifier experiment: {name}')
        train_classifier(PREPARED / 'manifest.csv', destination,
                         epochs=CLASSIFIER_EPOCHS, batch_size=CLASSIFIER_BATCH,
                         seed=SEED, device='cuda:0', image_size=224, **settings)
        torch.cuda.empty_cache()
    if not metrics_path.exists():
        raise RuntimeError(f'Missing classifier result: {metrics_path}')
    validation_results[name] = json.loads(metrics_path.read_text())

selected_classifier = max(validation_results, key=lambda name: validation_results[name]['f2'])
selected_classifier_dir = classifier_root / selected_classifier
(classifier_root / 'selection.json').write_text(json.dumps({
    'selection_split': 'validation', 'selection_metric': 'F2',
    'selected_experiment': selected_classifier,
    'validation_results': validation_results}, indent=2) + '\\n')
print('Selected classifier:', selected_classifier)
print(json.dumps(validation_results[selected_classifier], indent=2))

test_metrics_path = selected_classifier_dir / 'test_metrics.json'
if not test_metrics_path.exists():
    final_classifier_metrics = evaluate_classifier(
        PREPARED / 'manifest.csv', selected_classifier_dir / 'best.pt',
        test_metrics_path, batch_size=CLASSIFIER_BATCH, device='cuda:0')
else:
    final_classifier_metrics = json.loads(test_metrics_path.read_text())
print('Final classifier test metrics:', json.dumps(final_classifier_metrics, indent=2))
"""),
    code("""from fire_project.analysis import generate_gradcam, plot_classifier_results

if RUN_CLASSIFIER_ANALYSIS:
    classifier_figures = OUTPUT / 'figures' / 'classifier'
    created = plot_classifier_results(
        selected_classifier_dir / 'history.csv',
        selected_classifier_dir / 'test_predictions.csv', classifier_figures)
    created.append(generate_gradcam(
        selected_classifier_dir / 'best.pt',
        selected_classifier_dir / 'test_predictions.csv',
        classifier_figures / 'classifier_gradcam.png', device='cuda:0'))
    print('Classifier figures:', *created, sep='\\n')
"""),
    markdown("""## Fully fine-tune the improved fire detector

The existing milestone baseline used YOLO11n at 640 pixels for 30 epochs. This experiment uses the
pretrained YOLO11s checkpoint at 768 pixels for at most 60 epochs. Ultralytics validates after every epoch and
saves the checkpoint with the best validation fitness. The two T4 GPUs share the global batch.
"""),
    code("""detector_root = OUTPUT / 'detector_yolo11s_768'
detector_checkpoint = detector_root / 'train' / 'weights' / 'best.pt'
if RUN_DETECTOR_TRAINING and not detector_checkpoint.exists():
    detector_weights = detector_root / 'pretrained' / DETECTOR_MODEL
    command = [sys.executable, '-m', 'fire_project', 'train-detector',
               '--data', str(PREPARED / 'data.yaml'), '--output', str(detector_root),
               '--model', str(detector_weights), '--epochs', str(DETECTOR_EPOCHS),
               '--imgsz', str(DETECTOR_IMAGE_SIZE), '--batch', str(DETECTOR_BATCH),
               '--seed', str(SEED), '--device', DETECTOR_DEVICES]
    print('Starting:', ' '.join(command), flush=True)
    subprocess.run(command, cwd=CODE_ROOT, check=True)
if not detector_checkpoint.exists():
    raise RuntimeError(f'Missing detector checkpoint: {detector_checkpoint}')
print('Detector checkpoint:', detector_checkpoint)
"""),
    markdown("""## Detector threshold, final test, examples, and speed

The operational confidence threshold is selected on validation F2 to emphasize recall. Standard
held-out test mAP is then computed once with the selected checkpoint. Test images are categorized at
the operational threshold so that the report has true-positive, false-positive, and missed-fire
examples. Green boxes in the left panel are ground truth; the right panel shows model predictions.
"""),
    code("""from fire_project.analysis import (benchmark_detector, detector_examples,
                                               detector_threshold_sweep)
from fire_project.detector import evaluate as evaluate_detector

detector_analysis = OUTPUT / 'detector_analysis'
import csv
with (PREPARED / 'manifest.csv').open(newline='') as file:
    test_rows = [row for row in csv.DictReader(file) if row['split'] == 'test']
test_images = [Path(row['image']) for row in test_rows]

if RUN_DETECTOR_ANALYSIS:
    threshold_file = detector_analysis / 'selected_threshold.json'
    if not threshold_file.exists():
        selected_threshold = detector_threshold_sweep(
            PREPARED / 'data.yaml', detector_checkpoint, detector_analysis,
            thresholds=(0.10, 0.25, 0.40),
            imgsz=DETECTOR_IMAGE_SIZE, device='0')
    else:
        selected_threshold = json.loads(threshold_file.read_text())
    confidence = float(selected_threshold['threshold'])
    print('Selected detector threshold:', json.dumps(selected_threshold, indent=2))

    detector_test_path = detector_analysis / 'test_metrics.json'
    if not detector_test_path.exists():
        detector_test_metrics = evaluate_detector(
            PREPARED / 'data.yaml', detector_checkpoint, detector_test_path,
            imgsz=DETECTOR_IMAGE_SIZE, device='0')
    else:
        detector_test_metrics = json.loads(detector_test_path.read_text())
    print('Final detector test metrics:', json.dumps(detector_test_metrics, indent=2))

    example_summary = detector_examples(
        PREPARED / 'manifest.csv', detector_checkpoint,
        OUTPUT / 'figures' / 'detector_examples', confidence,
        imgsz=DETECTOR_IMAGE_SIZE, device='0')
    print('Detector image outcomes:', json.dumps(example_summary, indent=2))

    speed = benchmark_detector(detector_checkpoint, test_images,
                               detector_analysis / 'speed.json', confidence,
                               imgsz=DETECTOR_IMAGE_SIZE, device='0')
    print('Detector speed:', json.dumps(speed, indent=2))
else:
    confidence = 0.25
"""),
    markdown("""## Video demonstration

Set `VIDEO_SOURCE` to a path under `/kaggle/input` to use a real video. When it is left as `None`, the
notebook creates a clearly identified demonstration sequence from held-out test images. This fallback
tests the complete video reading, detection, annotation, and encoding path without claiming temporal
evaluation on real footage.
"""),
    code("""VIDEO_SOURCE = None

if RUN_VIDEO_DEMO:
    import cv2
    from ultralytics import YOLO

    if VIDEO_SOURCE is None:
        video_source = OUTPUT / 'constructed_test_sequence.mp4'
        fire_images = [Path(row['image']) for row in test_rows if int(row['fire']) == 1][:45]
        no_fire_images = [Path(row['image']) for row in test_rows if int(row['fire']) == 0][:45]
        selected_images = [image for pair in zip(fire_images, no_fire_images) for image in pair]
        first = cv2.imread(str(selected_images[0]))
        height, width = first.shape[:2]
        writer = cv2.VideoWriter(str(video_source), cv2.VideoWriter_fourcc(*'mp4v'),
                                 15.0, (width, height))
        for image_path in selected_images:
            frame = cv2.imread(str(image_path))
            frame = cv2.resize(frame, (width, height))
            for _ in range(3):
                writer.write(frame)
        writer.release()
        video_provenance = 'Constructed from held-out D-Fire test images; not real temporal footage.'
    else:
        video_source = Path(VIDEO_SOURCE)
        video_provenance = f'User-supplied video: {video_source}'

    video_output = OUTPUT / 'video_predictions'
    YOLO(str(detector_checkpoint)).predict(
        source=str(video_source), conf=confidence, imgsz=DETECTOR_IMAGE_SIZE,
        device='0', save=True, project=str(video_output), name='annotated', exist_ok=True,
        verbose=False)
    (video_output / 'provenance.txt').write_text(video_provenance + '\\n')
    print(video_provenance)
    print('Annotated video directory:', video_output / 'annotated')
"""),
    markdown("""## Final artifact inventory

The ZIP contains the selected checkpoints, metrics, experiment configuration, integrity audit, plots,
qualitative examples, speed measurement, and video demonstration. Download it from the saved Kaggle
version and keep the uncompressed directory available for report figures.
"""),
    code("""inventory = []
for path in sorted(OUTPUT.rglob('*')):
    if path.is_file():
        inventory.append({'path': str(path.relative_to(OUTPUT)), 'bytes': path.stat().st_size})
(OUTPUT / 'artifact_inventory.json').write_text(json.dumps(inventory, indent=2) + '\\n')

archive = shutil.make_archive('/kaggle/working/fire_final_results', 'zip', OUTPUT)
print('Created:', archive)
print('Files:', len(inventory))
print('Total output size:', f"{sum(item['bytes'] for item in inventory) / 1e6:.1f} MB")
for item in inventory:
    if item['path'].endswith(('.json', '.csv', '.png', '.mp4', '.pt')):
        print(item['path'], f"({item['bytes']:,} bytes)")
"""),
]


def main() -> None:
    for index, cell in enumerate(CELLS, 1):
        cell["id"] = f"completion-{index}"
    notebook = {"cells": CELLS,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                              "name": "python3"},
                             "language_info": {"name": "python"}},
                "nbformat": 4, "nbformat_minor": 5}
    DESTINATION.write_text(json.dumps(notebook, indent=1) + "\n")
    print(f"Created {DESTINATION}")


if __name__ == "__main__":
    main()
