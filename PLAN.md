# GuideTWSI · Small offline comparison

Question. Does selective local contrast enhancement improve the location and coverage of tactile paving in visually difficult frames, using the released YOLO11n segmentation model without retraining?

This is an exploratory check on RDome-2K. Before choosing the rule I inspected luminance statistics on 720 available images and three example RGB frames, and checked their prediction shapes. No ground-truth scores were used to choose parameters. No other sample is held out. The images are correlated and lack verified glare labels. Bright, dark or low-contrast pixels do not prove lens flare.

Use all 2,466 robot frames with the paired PNG masks. Run the released model on the original image at 640, confidence 0.25, standard non-maximum suppression IoU 0.7, one image per call. Keep all masks and take their union. Retain the raw masks for a check of coordinate handling.

Test one preprocessing change. Compute an 8-bit luminance histogram with OpenCV BGR to YCrCb. Apply CLAHE (clip limit 2, 8 by 8 tiles) to Y alone if at least 1% of pixels are near either endpoint combined (Y ≤ 10 or ≥ 245) or the difference between the 90th and 10th percentile is at most 32. Otherwise return the original image without a color round trip. These heuristic cutoffs remain fixed. Score the same frames for both methods, with unchanged masks for bypassed images. Report the two conditions descriptively and flag overlap.

Use the exact image grid for the comparison. For a 640 × 360 image and 640 × 384 prediction, remove 12 rows at each end. Separately emulate the public evaluator's PIL resize followed by nonzero conversion on the unchanged model. This diagnostic tests evaluation alignment only. No claim about the authors’ hardware or historical paper evaluation.

Primary outcome is the paired change in mean per-frame foreground IoU for eligible frames. Also report all-frame mean, pixel recall averaged over frames, empty predictions on positive frames, and near-edge vertical position. Use the last occupied row of the union, motivated by Sec. VII-B. Report absolute and signed row error on frames detected by both arms, plus missed frames separately. Positive error indicates an edge lower in the image. Count any false positive masks on empty references. For IoU and recall use zero on undefined denominators to match the release. Record preprocessing time on CPU, inference held fixed. No model sweep or threshold tuning. Improvements in pixels cannot establish changes in physical stopping distance or safety.
