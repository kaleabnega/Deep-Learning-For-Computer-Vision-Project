# Fire and flame detection project

This is a starting implementation of the two-stage plan in the proposal: a ResNet18
image classifier and a YOLO fire detector. The D-Fire dataset has been downloaded
locally to `data/raw/dfire_yolo` and prepared in `data/prepared`. These data files
are gitignored and are not bundled with the source. The first Kaggle baseline run
has completed; its metrics are recorded in `report/kaggle_baseline_results.json`.
The trained checkpoints remain in Kaggle outputs until downloaded.

The remaining proposal experiments are orchestrated by
`kaggle/final_project_completion.ipynb`. That notebook compares the original
ResNet18 fine-tuning setup with a frozen backbone and stronger augmentation,
fully fine-tunes YOLO11s at 768 pixels, selects thresholds on validation, and
creates the final plots, Grad-CAM, qualitative detections, video demonstration,
and inference-speed result in one saved Kaggle run.

The updated two-page milestone draft is `output/pdf/milestone.pdf`; its editable
CVPR 2026 source is `report/milestone.tex`. Add the group number to the PDF
filename before submission.

## Dataset

The local archive is a [public research mirror](https://huggingface.co/datasets/Stevebirth/fire-ulm-dfire)
of [D-Fire](https://github.com/gaia-solutions-on-demand/DFireDataset). The official
OneDrive link was inaccessible from this environment. Its published SHA-256,
`a128a072a0b17dc538c4c6660053fa37a5c29bbf6aef1c3b93885127adf51663`,
matches the downloaded ZIP. The extracted files have this layout:

```text
data/raw/dfire_yolo/train/images/*.jpg    data/raw/dfire_yolo/train/labels/*.txt
data/raw/dfire_yolo/val/images/*.jpg      data/raw/dfire_yolo/val/labels/*.txt
data/raw/dfire_yolo/test/images/*.jpg     data/raw/dfire_yolo/test/labels/*.txt
```

The flat archive layout `images` and `labels` under another source directory is also supported.
In that case the preparation command makes a seeded, stratified 70/15/15 split.
When a test split is supplied, it remains held out; if validation is missing,
10% of supplied training images become validation images. D-Fire annotations
typically use `0=smoke, 1=fire`. Verify this in the downloaded package; pass
`--fire-class-id 0` if your package reverses the IDs. The derived detector keeps
only fire boxes and treats smoke-only images as negatives.

The preparation step validates YOLO labels, creates a classification manifest,
single-class detector labels and `data.yaml`. It symlinks images, so keep the raw
archive in place after preparation. Near-duplicate frames may still cross splits;
this should be audited before making claims about generalization to new scenes.
The local archive contained 379 out-of-bounds boxes, which were clipped, and 18
zero-area boxes, which were discarded. Every change is listed in
`data/prepared/label_repairs.csv`; the original labels remain untouched. The
resulting split counts are 15,499 train, 1,722 validation, and 4,306 test.

## Setup and run

For Kaggle T4 x2, use the ready-to-import notebook and upload instructions in
[`kaggle/README.md`](kaggle/README.md). Its code bundle is
`kaggle/fire_project_code.zip`; the dataset ZIP is
`data/downloads/dfire_yolo_20261016.zip`.

Use Python 3.10+ and a CUDA GPU if available. Install PyTorch appropriate for
your hardware, then install the remaining dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

```bash
python3 -m fire_project train-classifier --manifest data/prepared/manifest.csv --output runs/classifier --epochs 10
python3 -m fire_project eval-classifier --manifest data/prepared/manifest.csv --checkpoint runs/classifier/best.pt --output runs/classifier/test_metrics.json
python3 -m fire_project train-detector --data data/prepared/data.yaml --output runs/detector --epochs 30
python3 -m fire_project eval-detector --data data/prepared/data.yaml --checkpoint runs/detector/train/weights/best.pt --output runs/detector/test_metrics.json
python3 -m fire_project predict-detector --checkpoint runs/detector/train/weights/best.pt --source path/to/video.mp4 --output runs/demo
```

Preparation is already complete. To reproduce it without overwriting the current
derived files, use a new output directory:

```bash
python3 -m fire_project prepare --source data/raw/dfire_yolo --output data/prepared_rebuild --repair-invalid-boxes
```

Run the data-preparation checks with `python3 -m unittest discover -s tests -v`.

Train and tune on train/validation only. Run each `eval-*` command after selecting
the final checkpoint and threshold. The classifier selects an F2-optimal threshold
on validation, emphasizing recall, and reports accuracy, precision, recall, F1,
ROC-AUC and a confusion matrix on the held-out test set. YOLO reports precision,
recall, mAP@0.5 and mAP@0.5:0.95. The completion notebook produces inference
speed, Grad-CAM, error examples, and a video demonstration from the selected
models.

## Source and limits

- [D-Fire dataset and citation](https://github.com/gaia-solutions-on-demand/DFireDataset)
- [Ultralytics training API](https://docs.ultralytics.com/modes/train/)
- [Ultralytics validation API](https://docs.ultralytics.com/modes/val/)

The official D-Fire page reports 21,527 images, including fire, smoke, both, and
neither. These are **dataset-source counts**, not measurements from this project.
This pipeline is for research and coursework, not a validated safety alarm.
