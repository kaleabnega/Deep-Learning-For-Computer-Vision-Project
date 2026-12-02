# Experimental records

This directory contains the compact machine-readable records used in the final
report.

- `baseline_test_metrics.json` records the ResNet18 classifier and YOLO11n
  baseline results.
- `detector/test_metrics.json` records final YOLO11s held-out box metrics.
- `detector/detector_thresholds.csv` and `selected_threshold.json` preserve the
  validation-only confidence comparison.
- `detector/training_results.csv` and `training_args.txt` preserve the 42
  completed epochs and the exact training configuration.
- `detector/speed.json` records the single-T4 inference benchmark.

The test split was not used to select the classifier threshold, detector
confidence, or validation-best checkpoints.
