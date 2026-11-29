# Final report source

This directory uses the official CVPR 2027 author kit. Compile `main.tex` with:

```text
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The resulting paper is six pages on US Letter paper. The submission PDF and
supplementary ZIP are built under `report/submission/`. `overleaf_source.zip` is
provided separately for importing into Overleaf and is not supplementary
material.

The report includes a Grad-CAM interpretation panel for representative correct
classifier decisions. `fig/classifier_gradcam_full.png` preserves the complete
Kaggle artifact; the paper uses `classifier_gradcam_correct_examples.png` so its
displayed outcomes remain consistent with the reported 0.19 operating threshold.

The course group number was not present in the proposal, milestone, repository,
or supplied instructions. Replace the literal `GroupNum` prefix in the two
submission filenames with the assigned group number before uploading.
