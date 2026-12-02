"""Build the Kaggle notebook checked into this project."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DESTINATION = ROOT / "notebooks" / "01_baseline_training.ipynb"


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": source.splitlines(keepends=True)}


CELLS = [
    markdown("""# D-Fire fire detection baselines

Attach two Kaggle Datasets: one made from `dfire_yolo_20261016.zip` and one made
from `fire_project_code.zip`. Kaggle extracts uploaded archives automatically.
Set **Accelerator = GPU T4 x2** and **Internet = On** in notebook settings.
Then use **Save Version → Save & Run All** to submit the background run.

The source archive preserves the published train/validation/test split. This
notebook prepares machine-local paths, trains ResNet18, then trains a one-class
YOLO detector. Test metrics are written only after each model finishes training.
"""),
    code("""from pathlib import Path

INPUT = Path('/kaggle/input')
if not INPUT.is_dir():
    raise RuntimeError('Run this notebook in Kaggle after attaching the two datasets.')

data_roots = sorted(p for p in INPUT.rglob('dfire_yolo')
                    if p.is_dir() and all((p / s / 'images').is_dir()
                                          for s in ('train', 'val', 'test')))
code_roots = sorted(p.parent for p in INPUT.rglob('requirements.txt')
                    if (p.parent / 'fire_project').is_dir())
if len(data_roots) != 1 or len(code_roots) != 1:
    raise RuntimeError(f'Expected one D-Fire dataset and one code bundle; '
                       f'found data={data_roots}, code={code_roots}. '
                       'Upload both ZIP files as separate Kaggle Datasets and attach them here.')

DATA_ROOT, CODE_ROOT = data_roots[0], code_roots[0]
print('Data:', DATA_ROOT)
print('Code:', CODE_ROOT)
"""),
    code("""import subprocess
import sys

# Kaggle includes PyTorch. This installs any missing project packages; Internet must be on.
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-input',
                '-r', str(CODE_ROOT / 'requirements.txt')], check=True)

import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
if not torch.cuda.is_available():
    raise RuntimeError('Enable a Kaggle GPU accelerator before training.')
"""),
    markdown("""## Run configuration

The classifier uses GPU 0. YOLO uses both GPUs when T4 x2 is available.
Its batch size is the total across the two GPUs. Set either `RUN_*` flag to
`False` to run only one model. Scratch labels go to `/tmp`, while checkpoints
and metrics go to `/kaggle/working/fire_runs` for download after the run.
"""),
    code("""RUN_CLASSIFIER = True
RUN_DETECTOR = True
CLASSIFIER_EPOCHS = 10
DETECTOR_EPOCHS = 30
CLASSIFIER_BATCH = 32
DETECTOR_BATCH = 16

if not (RUN_CLASSIFIER or RUN_DETECTOR):
    raise ValueError('Enable at least one model.')

command = [sys.executable, str(CODE_ROOT / 'scripts' / 'run_baseline_training.py'),
           '--source', str(DATA_ROOT),
           '--output', '/kaggle/working/fire_runs',
           '--prepared', '/tmp/fire_prepared',
           '--classifier-epochs', str(CLASSIFIER_EPOCHS),
           '--detector-epochs', str(DETECTOR_EPOCHS),
           '--classifier-batch', str(CLASSIFIER_BATCH),
           '--detector-batch', str(DETECTOR_BATCH)]
if not RUN_CLASSIFIER:
    command.append('--skip-classifier')
if not RUN_DETECTOR:
    command.append('--skip-detector')
print('Starting:', ' '.join(command), flush=True)
subprocess.run(command, check=True)
"""),
    code("""import json

RESULTS = Path('/kaggle/working/fire_runs')
for name in ('classifier', 'detector'):
    path = RESULTS / name / 'test_metrics.json'
    if path.exists():
        print(f'{name} test metrics:')
        print(json.dumps(json.loads(path.read_text()), indent=2))
    else:
        print(f'{name}: test metrics not available yet')
print('Saved artifacts:')
for path in sorted(RESULTS.rglob('*')):
    if path.is_file() and path.suffix in ('.json', '.pt', '.csv'):
        print(path.relative_to(RESULTS), f'({path.stat().st_size:,} bytes)')
"""),
    markdown("""## Export the two baseline checkpoints

This cell gives the two different `best.pt` files descriptive names and places
them in one ZIP file. Download `baseline_checkpoints.zip` from the Kaggle
notebook output after the saved version finishes.
"""),
    code("""import hashlib
import shutil

EXPORT_DIR = Path('/kaggle/working/baseline_checkpoints')
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

checkpoint_sources = {
    'resnet18_fire_classifier_best.pt': RESULTS / 'classifier' / 'best.pt',
    'yolo11n_fire_detector_best.pt': RESULTS / 'detector' / 'train' / 'weights' / 'best.pt',
}
export_manifest = {
    'classifier': {'architecture': 'ResNet18', 'epochs': CLASSIFIER_EPOCHS,
                   'image_size': 224, 'checkpoint': 'resnet18_fire_classifier_best.pt'},
    'detector': {'architecture': 'YOLO11n', 'epochs': DETECTOR_EPOCHS,
                 'image_size': 640, 'checkpoint': 'yolo11n_fire_detector_best.pt'},
}

for export_name, source in checkpoint_sources.items():
    if not source.is_file():
        raise FileNotFoundError(f'Expected checkpoint was not produced: {source}')
    destination = EXPORT_DIR / export_name
    shutil.copy2(source, destination)
    export_manifest[export_name] = {
        'bytes': destination.stat().st_size,
        'sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
    }

(EXPORT_DIR / 'checkpoint_manifest.json').write_text(
    json.dumps(export_manifest, indent=2) + '\\n')
archive = Path(shutil.make_archive('/kaggle/working/baseline_checkpoints',
                                   'zip', root_dir=EXPORT_DIR))
print('Download this file from the Kaggle Output tab:')
print(archive, f'({archive.stat().st_size:,} bytes)')
for path in sorted(EXPORT_DIR.iterdir()):
    print(' -', path.name, f'({path.stat().st_size:,} bytes)')
"""),
]


def main() -> None:
    for index, cell in enumerate(CELLS, 1):
        cell["id"] = f"cell-{index}"
    notebook = {"cells": CELLS,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                            "name": "python3"},
                             "language_info": {"name": "python"}},
                "nbformat": 4, "nbformat_minor": 5}
    DESTINATION.write_text(json.dumps(notebook, indent=1) + "\n")
    print(f"Created {DESTINATION}")


if __name__ == "__main__":
    main()
