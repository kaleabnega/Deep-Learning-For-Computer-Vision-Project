"""Build the notebook that demonstrates the included trained detector."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DESTINATION = ROOT / "notebooks" / "04_detector_demo.ipynb"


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
    markdown("""# Fire detector demonstration

This notebook loads the final YOLO11s checkpoint included with the source-code
submission and runs it on the included constructed video. The video alternates
held-out D-Fire fire-positive and fire-negative images. It verifies model loading
and frame-by-frame inference; it is not natural temporal footage.
"""),
    code("""from pathlib import Path
import hashlib
import json

ROOT = Path.cwd().resolve()
if not (ROOT / 'demo').is_dir() and (ROOT.parent / 'demo').is_dir():
    ROOT = ROOT.parent
if not (ROOT / 'demo').is_dir():
    raise RuntimeError('Run this notebook from the repository root or notebooks directory.')

CHECKPOINT = ROOT / 'demo' / 'models' / 'fire_detector_yolo11s_best.pt'
SOURCE = ROOT / 'demo' / 'inputs' / 'constructed_test_sequence.mp4'
OUTPUT = ROOT / 'demo' / 'outputs' / 'notebook_demo'
EXPECTED_SHA256 = 'fff394475d7b0074c0358513e32d7b10465295a125a6b786514452d232814570'

digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
if digest != EXPECTED_SHA256:
    raise RuntimeError(f'Checkpoint checksum mismatch: {digest}')
print('Checkpoint:', CHECKPOINT)
print('Input:', SOURCE)
print('Output:', OUTPUT)
"""),
    markdown("""Install the dependencies from the repository root before running:

```bash
python -m pip install -r requirements.txt
```
"""),
    code("""import torch
from ultralytics import YOLO

device = '0' if torch.cuda.is_available() else 'cpu'
model = YOLO(str(CHECKPOINT))
results = model.predict(
    source=str(SOURCE), conf=0.25, imgsz=768, device=device,
    save=True, project=str(OUTPUT), name='predictions', exist_ok=True,
    verbose=False, stream=True)
frame_count = sum(1 for _ in results)

summary = {
    'frames': frame_count,
    'device': device,
    'confidence': 0.25,
    'image_size': 768,
    'output': str(OUTPUT / 'predictions'),
}
(OUTPUT / 'demo_run.json').write_text(json.dumps(summary, indent=2) + '\\n')
summary
"""),
    code("""from IPython.display import Video, display

videos = sorted((OUTPUT / 'predictions').glob('*.avi')) + sorted((OUTPUT / 'predictions').glob('*.mp4'))
if not videos:
    raise RuntimeError(f'No annotated video found under {OUTPUT / "predictions"}')
display(Video(str(videos[0]), embed=True))
"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

DESTINATION.write_text(json.dumps(notebook, indent=1) + "\n")
print(f"Wrote {DESTINATION}")
