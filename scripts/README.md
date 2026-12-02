# Utility scripts

- `run_baseline_training.py` prepares D-Fire and runs the classifier and YOLO11n
  baseline from a local process or Kaggle.
- `build_kaggle_bundle.py` packages the minimal code bundle used as a private
  Kaggle Dataset.
- `build_source_submission.py` creates the complete source-code submission ZIP,
  including the trained detector and demo artifacts.
- `build_presentation.py` regenerates the final PowerPoint presentation when
  run from the full repository, where the report figures under `docs/` are
  available.
- `notebook_builders/` contains deterministic generators for the four notebooks.

Run scripts from the repository root so their documented relative paths remain
easy to inspect.
