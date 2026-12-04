# Trained-model demonstration

This directory provides a complete inference demonstration for the final
YOLO11s fire detector and preserves the trained classifier and detector
baseline checkpoints used in the experiments.

## Included files

- `models/fire_detector_yolo11s_best.pt`: validation-best final YOLO11s detector.
- `models/resnet18_fire_classifier_best.pt`: validation-best, fully fine-tuned
  ResNet18 fire/no-fire classifier.
- `models/yolo11n_fire_detector_best.pt`: validation-best YOLO11n detector baseline.
- `models/model_info.json` and `models/baseline_model_info.json`: training
  configuration, sizes, and SHA-256 checksums for the included checkpoints.
- `inputs/classifier_example.jpg`: held-out fire-positive example for the
  classifier demonstration.
- `expected_outputs/classifier_example_prediction.json`: saved ResNet18
  probability and decision for the example image.
- `inputs/constructed_test_sequence.mp4`: 90 held-out D-Fire images arranged as
  a short frame sequence.
- `expected_outputs/constructed_test_sequence.avi`: annotated output generated
  from the included checkpoint at confidence 0.25 and image size 768.
- `run_demo.py`: command-line inference entry point.
- `run_classifier_demo.py`: ResNet18 image-classification entry point.

The video is a software demonstration constructed from test images. It is not
natural temporal footage and should not be used to measure detection delay,
flicker stability, or false alarms per hour.

Run the ResNet18 classifier example from the repository root:

```bash
python demo/run_classifier_demo.py
```

The command verifies the classifier checkpoint, loads the validation-selected
threshold saved inside it, and writes the fire probability and decision to
`demo/outputs/classifier_example_prediction.json`. A different image or image
directory can be supplied with `--source`.

## Run

From the repository root:

```bash
python demo/run_demo.py
```

Predictions are written to `demo/outputs/predictions/`, and the run settings are
recorded in `demo/outputs/demo_run.json`.

Run on a different image, directory, or video:

```bash
python demo/run_demo.py \
  --source /path/to/input.jpg \
  --output /path/to/output \
  --device 0
```

The selected validation confidence is 0.25. The `--confidence` option can be
used to inspect a different warning operating point. The included checkpoint is
verified against its recorded SHA-256 checksum before inference.

Run the YOLO11n baseline on the same demonstration input with its original
640-pixel input size:

```bash
python demo/run_demo.py \
  --checkpoint demo/models/yolo11n_fire_detector_best.pt \
  --image-size 640 \
  --output demo/outputs/yolo11n
```

The ResNet18 checkpoint can also be evaluated on the full prepared D-Fire test
manifest using the project CLI:

```bash
python -m fire_project eval-classifier \
  --manifest data/prepared/manifest.csv \
  --checkpoint demo/models/resnet18_fire_classifier_best.pt \
  --output runs/classifier/test_metrics.json
```

Its saved validation-selected fire threshold is 0.24. The checkpoint stores the
complete ResNet18 state, image size, augmentation setting, seed, and threshold.
