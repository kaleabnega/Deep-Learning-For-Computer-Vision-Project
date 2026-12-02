# Notebook guide

The notebooks are numbered in the order in which they were used. They contain
clean source cells without saved execution state; final metrics and generated
artifacts are retained under `results/`, `docs/supplementary/`, and `demo/`.

## 01 — Baseline training

`01_baseline_training.ipynb` trains the fully fine-tuned ResNet18 classifier and
the YOLO11n detector baseline. It prepares the supplied D-Fire splits in `/tmp`
and saves checkpoints and test metrics under `/kaggle/working/fire_runs`. Its
last cell exports `/kaggle/working/baseline_checkpoints.zip`, containing clearly
named ResNet18 and YOLO11n checkpoint files plus a checksum manifest.

## 02 — Final experiments

`02_final_experiments.ipynb` contains the complete experimental workflow:

1. validate labels and audit possible cross-split duplicates;
2. compare three ResNet18 transfer-learning settings;
3. select the classifier and its threshold using validation F2;
4. create classifier curves, a confusion matrix, ROC/PR curves, and Grad-CAM;
5. fully fine-tune pretrained YOLO11s at 768 pixels;
6. select an operating confidence on validation data;
7. evaluate once on the supplied test split;
8. save qualitative detections, runtime results, and a video demonstration.

The detector is configured for at most 60 epochs. The reported run was stopped
after 42 completed epochs, after the validation-best checkpoint had been saved.

## 03 — Saved detector evaluation

`03_evaluate_saved_detector.ipynb` reproduces the final detector evaluation
without retraining. It loads the preserved `best.pt`, restores the training
record, performs the validation threshold sweep, evaluates the test split,
creates qualitative examples, benchmarks one-T4 inference, and exports the
demonstration video.

## 04 — Included-model demo

`04_detector_demo.ipynb` loads the checkpoint and demonstration input included
in this repository. It is the shortest notebook for verifying model inference.

## Kaggle setup

The training and evaluation notebooks expect:

1. a private Kaggle Dataset containing the D-Fire archive;
2. a private Kaggle Dataset created from `dist/fire_project_code.zip`; and
3. for notebook 03, a dataset containing the saved `best.pt`, `results.txt`, and
   `args.txt` from the detector run.

Create the compact code bundle locally with:

```bash
python scripts/build_kaggle_bundle.py
```

The output is `dist/fire_project_code.zip`. Attach the required datasets to the
notebook, select **GPU T4 x2** for training or at least one T4 for evaluation,
turn Internet access on for dependency and pretrained-weight downloads, and use
**Save Version → Save & Run All**.

The notebooks locate a code bundle by finding a directory that contains both
`requirements.txt` and `fire_project/`, so the Kaggle Dataset slug can be any
name. They identify the D-Fire archive from its `train`, `val`, and `test`
image directories rather than relying on a fixed Kaggle path.

The D-Fire dataset is not included in the repository. Download information and
the expected directory layout are documented in the root `README.md`.
