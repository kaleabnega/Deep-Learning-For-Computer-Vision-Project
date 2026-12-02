# Final report source

This directory contains the editable source for the six-page CVPR-style final
report. It uses the official CVPR 2027 author kit files required by the course.

Compile with:

```text
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The submission-ready PDF is stored one directory above as
`2 - Report - Fire and Flame Detection.pdf`.

The report includes the Grad-CAM panel used for representative correct
classifier decisions. `fig/classifier_gradcam_full.png` preserves the full
Kaggle artifact, while the paper uses
`fig/classifier_gradcam_correct_examples.png` so the displayed outcomes remain
consistent with the reported 0.19 classifier threshold.
