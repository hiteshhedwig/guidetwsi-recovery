# Finding missed tactile paving at half resolution

**Hitesh Kumar · Independent offline study of GuideTWSI**  
[One-page brief](recovery/GuideTWSI_recovery.pdf) · [Download code and viewer](https://github.com/hiteshhedwig/guidetwsi-recovery/archive/refs/heads/main.zip) · [Try one frame](recovery/REPRODUCE.md#try-one-frame) · [Results](recovery/results/summary.csv)

Can a smaller view recover missed warning tiles without making ordinary pavement trigger the detector? I tested the [released YOLO11n-seg checkpoint](https://github.com/DARoSLab/GuideTWSI/tree/953197f0bbd43a51e521dbbc5cf2923207f25888) on [real RDome-2K images](https://www.kaggle.com/datasets/guidedogrobot/guidetwsi). The model weights and the 0.25 confidence threshold stayed fixed.

On **1,059 frames reserved for this comparison**, mean foreground IoU rose from **80.54% to 84.51%**. A texture check followed by a half-resolution retry recovered **46 of 149** original misses at IoU ≥ 0.5. It preserved the other 910 predictions pixel for pixel. On 312 enlarged background crops, the number of nonempty masks rose from 41 to 44.

![A recovered paving mask, a 42-pixel overshoot despite good overlap, and an extra detection on a background crop](recovery/results/examples.png)

**Inspect all 149 misses.** Download the ZIP above, extract it and open `recovery/GuideTWSI_explorer.html` in a browser. No installation or GPU is required.

The original mask was empty in all three examples. The center example shows why I also measured the lowest occupied row. The [paper's stopping logic in §VII-B](https://arxiv.org/pdf/2603.07060#page=7) uses that pixel as a proximity cue. Frame 1206 scored 0.831 IoU while placing the edge 42 pixels too low. Images and labels by Hwang et al. The examples illustrate an interior edge, the largest new row error and a background trigger.

## What did the extra work buy?

![Two bar charts comparing recoveries and additional background detections at several operating points](recovery/results/tradeoffs.png)

| Policy after an empty mask | Mean IoU | Recovered at IoU ≥ 0.5 | New masks | Extra crop detections | New masks with row error >20 px |
|---|---:|---:|---:|---:|---:|
| No retry | 80.54% | 0 | 0 | 0 | — |
| Confidence 0.10 at original size | 82.88% | 28 | 38 | 40 | 6 |
| Confidence 0.05 at original size | 84.01% | 44 | 54 | 64 | 7 |
| Reflected border with texture check | 83.76% | 39 | 40 | 6 | 0 |
| Half resolution alone | 84.79% | 50 | 50 | 6 | 5 |
| **Half resolution with texture check** | **84.51%** | **46** | **46** | **3** | **2** |

The smaller input accounts for the recovery. The check **trades four recoveries for three fewer background detections and three fewer large row errors** compared with an unconditional half-size retry. At a similar recovery count, lowering confidence to 0.05 added 64 crop detections. These are two different populations. Combining the counts into a single precision estimate would be misleading.

### How it works

1. Run the checkpoint at input width 640. Return the union of all masks if any foreground exists.
2. For an empty output, compute normalized autocorrelation of the original luminance after bandpass filtering. Repeated dome spacing can create a strong peak. Use the maximum over offsets of 40–96 original pixels and skip the retry below 0.12. Shadows, grooves and regular bricks can also pass.
3. Run the same weights once at width 320. Restore the highest-confidence nonempty mask to the original 640 × 360 coordinates. Keep confidence 0.25 and NMS IoU 0.70.

The inference entry point is [half.py](recovery/half.py) with image operations in [retry.py](recovery/retry.py). It uses one image at a time, with no labels, frame numbers, model fitting or tracking. Image scale is a plausible explanation for the effect. Resampling also changes blur, feature sampling and padding, so the experiment does not identify a unique cause.

### What the robot would still need

- **Boundary reliability.** Of 46 recoveries, 41 had row error ≤10 px. The reference reaches the final two rows in 38. Only 3 of the 8 interior cases were within 10 px. An empty output has no original edge to compare. [Boundary measurements](recovery/results/edges.csv)
- **Negative footage.** Every full image is positive. The crop test excludes an annotated margin of 12 pixels and enlarges a 320 × 180 patch by 2×. Of 271 originally clear crops, 3 triggered. Separate checks on 300 surface patches and 155 road images added 2 and 0 masks respectively. These external images lack tactile labels. None of these counts estimates false stops. [External measurements](recovery/results/external.csv)
- **Latency.** The method retried 125 of 1,059 frames. Three paired runs on an RTX 3060 Laptop gave mean 7.96 → 8.89 ms and p95 9.66 → 14.64 ms. Retried frames averaged 14.54 ms. The crop mix gave 7.18 → 9.64 ms. The actual cost depends on how often paving is absent. [Timing](recovery/results/latency.csv)
- **Next test.** On continuous held-out approaches and negative walks, log the first stable edge crossing, its jitter, extra triggers per minute and latency on the robot. The present measurements cover single-image segmentation only.

## How much depends on one location?

![Counts of recovered masks and original misses by contiguous image ID block](recovery/results/blocks.png)

Ten of the 16 comparison blocks with misses improved. Block 28 supplied 17 of the 46 recoveries. Removing each block in turn left a gain between **2.69 and 4.24 points**. The blocks are based on image IDs. Multiple blocks can share a site. An earlier baseline and contrast pilot evaluated all images, so this is a reserved comparison for the new method within a previously examined dataset.

I initially chose a reflected-border retry. Validation showed a simpler half-resolution control worth checking, and I recorded both candidates before scoring the comparison blocks. The [initial protocol](recovery/PROTOCOL.md), [selection rule](recovery/SELECTION.md), [decision record](recovery/LOCK.md), [block results](recovery/results/blocks.csv), [all 149 misses](recovery/results/misses.csv) and [full method table](recovery/results/summary.csv) show the sequence and other settings. Across all 2,466 frames including development, validation and gap images, mean foreground IoU was 81.09% → 84.47% and 90 of 329 empty predictions were recovered. This pooled number is descriptive.

Every method uses the same correction for letterbox padding. These are paired per-image foreground scores from the released checkpoint. The paper reports a different baseline in Table III. No part of the gain here comes from changing the baseline mask mapping.

## Verify

From the recovery directory, run `python3 verify.py` with standard Python. Download the HTML file and open it locally to inspect all 149 misses and the six background crops that triggered an unconditional half-size retry. The viewer works offline. A second GPU run reproduced all per-input and aggregate score tables byte for byte. A [CPU check](recovery/results/cpu_check.csv) matched the recovered masks and crop counts. Eight original masks differed by one pixel in area across devices. [Reproduction steps, hardware, controls and data sources](recovery/REPRODUCE.md)
