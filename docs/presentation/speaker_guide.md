# Seven-minute presentation guide

The eight content slides total approximately 6 minutes 50 seconds. The Q&A slide is not part of the timed talk. Rehearse transitions so each presenter begins immediately after the previous slide.

## Slide 1 — Awny Atya — 30 seconds

“Our project studies fire and flame detection in still images. We use two complementary transfer-learning models: ResNet18 decides whether an image contains fire, and YOLO localizes visible flame regions. Our goal is high sensitivity while still understanding false alarms.”

## Slide 2 — Awny Atya — 50 seconds

“Visual fire monitoring is difficult because distant flames can be tiny, while glare, lamps, and reflections can look like fire. D-Fire contains 21,527 images from surveillance, web, and public sources. Only 27.05 percent are fire-positive under our definition, so accuracy alone would be misleading. We preserve the supplied 72/8/20 train, validation, and test split. Validation selects models and thresholds; the test set is reserved for final evaluation.”

## Slide 3 — Fares Hamad — 55 seconds

“We align both tasks to one fire-specific target. The ImageNet-pretrained ResNet18 is fully fine-tuned with class-weighted binary cross-entropy. Its validation-selected probability threshold is 0.19. In parallel, a pretrained YOLO detector learns one fire class from bounding boxes, with an operating confidence selected on validation. We retain two stages because the classifier provides sensitive scene-level screening, while the detector shows an operator where the evidence occurs.”

## Slide 4 — Fares Hamad — 55 seconds

“ResNet18 achieves 96.31 percent accuracy, 96.68 percent recall, 93.13 percent F1, and 98.81 percent ROC-AUC on 4,306 held-out images. It misses 37 of 1,115 fire-positive images. Grad-CAM shows that the positive response overlaps visible flame and glow. The negative example still activates near a bright ridge, which supports our concern about illumination cues. Grad-CAM is qualitative score sensitivity, not a segmentation mask.”

## Slide 5 — Robera Abera — 55 seconds

“Our baseline is YOLO11n at 640 pixels for 30 epochs. The improved practical configuration uses YOLO11s at 768 pixels and completed 42 epochs. Training losses decrease and validation metrics continue to improve with smaller late gains. Because capacity, resolution, and training duration change together, this experiment measures the combined configuration and does not identify one causal factor.”

## Slide 6 — Robera Abera — 65 seconds

“The improved detector performs better on every held-out metric. Recall rises from 56.39 to 65.91 percent, a gain of 9.52 points. mAP at IoU 0.5 rises by 7.42 points, and mAP from 0.5 to 0.95 rises by 5.35 points. Validation F2 selects confidence 0.25 for displayed warnings. This operating threshold does not manufacture the mAP improvement because standard mAP uses the evaluator’s confidence sweep.”

## Slide 7 — Kaleab Nega — 55 seconds

“Clear flames are localized successfully. A bright degraded region creates a false positive, while a small dim flame near an image edge is missed. These examples match the main safety challenge: balancing missed fires and false alarms under difficult imaging. On one Tesla T4, the detector reaches 50.91 frames per second, including preprocessing and postprocessing. We demonstrated frame-by-frame inference, but did not evaluate natural continuous video.”

## Slide 8 — Kaleab Nega — 50 seconds

“Transfer learning gives strong image classification and useful localization without collecting new data. The larger detector improves recall and mAP, while Grad-CAM and failure examples clarify remaining weaknesses. Our limitations include combined configuration changes, possible related scenes across supplied splits, imperfect labels, and still-image evaluation. Future work should use controlled ablations, external scene-grouped testing, and continuous unseen videos. This is a strong research baseline, not a deployment-ready alarm system.”

## Q&A preparation

Be ready to explain why F2 was used, why smoke-only images are negative, why the detector comparison is not a controlled ablation, why mAP@0.5:0.95 is lower than mAP@0.5, and why the video demonstration is not a natural-video evaluation.
