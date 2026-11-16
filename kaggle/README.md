# Kaggle run instructions

The two files to upload are:

1. `data/downloads/dfire_yolo_20261016.zip` (3.0 GB): the D-Fire image/label archive.
2. `kaggle/fire_project_code.zip` (about 10 KB): the training code bundle.

Create a **private Kaggle Dataset** from each ZIP, then attach both datasets to a
new notebook imported from `kaggle/fire_training.ipynb`. Kaggle automatically
extracts uploaded ZIP files, and the notebook finds their extracted directories.
The [Kaggle Dataset guide](https://www.kaggle.com/docs/datasets) describes ZIP
uploads and private datasets.

In notebook settings, choose **GPU T4 x2** and turn **Internet on**. The Internet
setting is needed for package installation and pretrained model weights. Run the
notebook with **Save Version → Save & Run All**. The [Kaggle Notebook guide](https://www.kaggle.com/docs/notebooks)
describes accelerators and saved outputs.

The notebook uses ResNet18 on GPU 0, then a one-class YOLO11n detector on both
GPUs. Training and validation use the provided D-Fire split; the test split is
evaluated after a model finishes. Set `RUN_CLASSIFIER` or `RUN_DETECTOR` to
`False` in the configuration cell if you want only one model. The YOLO batch
setting is the global batch across the two GPUs.

Check the notebook version's output files under `fire_runs/`:

```text
fire_runs/run_info.json
fire_runs/classifier/best.pt
fire_runs/classifier/history.csv
fire_runs/classifier/validation_metrics.json
fire_runs/classifier/test_metrics.json
fire_runs/detector/train/weights/best.pt
fire_runs/detector/test_metrics.json
```

The image symlinks and generated labels are created in `/tmp/fire_prepared`, so
they do not fill the saved notebook output. The output directory contains the
model checkpoints and metrics. A failed run records its error in `run_info.json`.
The team has reported a successful first Kaggle run. Its metrics are recorded in
`report/kaggle_baseline_results.json`; download the saved checkpoints from Kaggle
if further experiments or local inference are needed. Creating this notebook
alone does not submit a new job.

If you edit the Python source before uploading, regenerate the bundle with
`python3 kaggle/build_code_bundle.py`.
