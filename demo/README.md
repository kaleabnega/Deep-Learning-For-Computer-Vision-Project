# Trained-model demonstration

This directory provides a complete inference demonstration for the final
YOLO11s fire detector.

## Included files

- `models/fire_detector_yolo11s_best.pt`: validation-best detector checkpoint.
- `inputs/constructed_test_sequence.mp4`: 90 held-out D-Fire images arranged as
  a short frame sequence.
- `expected_outputs/constructed_test_sequence.avi`: annotated output generated
  from the included checkpoint at confidence 0.25 and image size 768.
- `run_demo.py`: command-line inference entry point.

The video is a software demonstration constructed from test images. It is not
natural temporal footage and should not be used to measure detection delay,
flicker stability, or false alarms per hour.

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
