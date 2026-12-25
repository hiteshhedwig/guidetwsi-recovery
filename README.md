# Recovering warning tiles that GuideTWSI missed

At a crossing, rows of raised bumps underfoot warn blind and low-vision pedestrians that the curb is near. The [guide robot in the GuideTWSI paper](https://arxiv.org/pdf/2603.07060#page=7) looks for those same bumps with a downward-facing camera. It marks the tile in each image and uses the lowest marked pixel to decide when to stop.

I tested the [released model](https://github.com/DARoSLab/GuideTWSI/tree/953197f0bbd43a51e521dbbc5cf2923207f25888) on 1,059 camera images, each with a labeled warning tile. **In 149 images the model found no tile at all.** That left no edge to use as a stopping cue.

I added a check for the repeating pattern of bumps. When that pattern was strong but the model found nothing, I ran the same model once at half size. **The retry recovered 46 of those 149 misses (31%)** without retraining.

![The camera sees a strip of raised bumps. The original model marks no paving. A second pass at half size recovers the strip.](recovery/results/before-after.png)

*Frame 860 from [RDome-2K](https://www.kaggle.com/datasets/guidedogrobot/guidetwsi), Hwang et al. The dashed line traces the labeled edge. Green shows the model’s prediction. The retry placed the lowest pixel two rows below the label.*

[One-page brief](recovery/GuideTWSI_recovery.pdf) · [Download code and viewer](https://github.com/hiteshhedwig/guidetwsi-recovery/archive/refs/heads/main.zip) · [Reproduce frame 860](recovery/REPRODUCE.md#try-one-frame)

## What problem did the paper leave open?

Earlier datasets mostly showed long, raised strips that guide people along a path. A robot approaching a curb needs to recognize **rows of round bumps** from much closer to the ground. [Hwang et al. (ICRA 2026)](https://arxiv.org/abs/2603.07060) combined synthetic images and real robot footage to address that gap.

The robot stopped successfully in [100 of 104 trials](https://arxiv.org/pdf/2603.07060#page=8). In the remaining trials, the authors described late detections under difficult lighting, including severe lens flare. That raised a question for me. **Could the existing model pick up a warning tile it had already missed, without also flagging ordinary pavement?**

I tested the model on individual images. Whether the retry would have prevented any of the four unsuccessful stops remains an open question.

## What I changed

Some missed tiles filled much of the camera view. I tried shrinking the image so the same pattern of bumps would appear at a different scale. Running this extra pass on every miss also picked up ordinary pavement, so I added a check first.

1. **Keep existing detections.** Run the model on the 640 × 360 image. If it marks any paving, return that prediction unchanged.
2. **Look for repetition.** When the model finds nothing, check whether the image contains a pattern that repeats at regular spacing, like the bumps on a warning tile.
3. **Try once at 320 × 180.** If the pattern is strong enough, run the same model on the smaller image. Map the result back to the original camera view.

Only 125 of the 1,059 frames needed a second pass. All 910 original nonempty predictions stayed identical. The model weights and confidence threshold stayed fixed.

## How much did it help?

I counted a recovery only when the prediction overlapped the labeled tile well enough to score at least 50% on **intersection over union (IoU)**. This score divides the area the two regions share by the total area they cover together. An empty prediction scores zero.

| On the same 1,059 images | Original model | With the retry |
|---|---:|---:|
| Images with no paving detected | 149 | **103** |
| Average overlap with the labeled paving | 80.54% | **84.51%** |
| Average processing time per image | 7.96 ms | 8.89 ms |

The gain was **3.97 percentage points**. The cost averaged **0.93 ms** per image on an RTX 3060 Laptop. Frames that actually needed a retry took 14.54 ms on average.

### Why not just lower the confidence threshold?

A lower threshold lets the model accept predictions it would normally discard. To see how often that would mark ordinary pavement, I also tested 312 crops taken away from the labeled tiles. The original model already marked 41 of them.

| Change after an empty prediction | Misses recovered | Extra detections on background crops |
|---|---:|---:|
| Lower confidence from 0.25 to 0.05 | 44 | 64 |
| Retry at half size on every miss | 50 | 6 |
| **Check for repetition, then retry at half size** | **46** | **3** |

**Shrinking the image recovered the tiles.** The pattern check filtered out three background detections at the cost of four recoveries. It also cut the number of new predictions with a bottom edge error over 20 pixels from five to two.

## A good outline can still give the robot a poor stopping cue

![Three cases showing a recovered tile, a mask that extends too far down and a background patch mistaken for a tile](recovery/results/examples.png)

In **frame 1206**, the new prediction scored 83.1% overlap. But the labeled tile ended at row 317, and the prediction reached row 359. That **42-pixel error** affected the very point the robot uses to decide when to stop.

Of the 46 recoveries, 38 had labels reaching the bottom two rows, where agreement is easier. Of the eight whose labeled edge ended higher in the image, only three landed within ten pixels. My next test would track that edge across consecutive frames on real approaches and measure late stops, unnecessary stops and processing delay.

**Inspect the evidence.** [Download the ZIP](https://github.com/hiteshhedwig/guidetwsi-recovery/archive/refs/heads/main.zip), extract it and open `recovery/GuideTWSI_explorer.html` in a browser. Step through every original miss, compare the predicted and labeled regions, or turn off the repetition check. No installation or GPU required.

## Experiment details

<details>
<summary><strong>How the comparison was set up</strong></summary>

I used [RDome-2K](https://www.kaggle.com/datasets/guidedogrobot/guidetwsi) images grouped into consecutive ID blocks. I used 670 frames for development and 321 for validation, reserved 1,059 for this comparison and left 416 as gaps. An earlier pilot had already scored the original model on the whole dataset. These blocks can share locations.

I first tried reflecting the image borders. During validation the simpler half-size retry looked promising, so I recorded both choices before scoring the reserved blocks. Every method uses the same correction for image padding. The baseline here comes from my run of the public checkpoint. The paper reports a different score in Table III.

![Recoveries and original misses in each of the 18 comparison blocks](recovery/results/blocks.png)

One block supplied 17 of the 46 recoveries. Removing each block in turn left a gain of 2.69–4.24 points. Across all 2,466 images, including development and validation, mean IoU rose from 81.09% to 84.47%.

[Protocol](recovery/PROTOCOL.md) · [Selection rule](recovery/SELECTION.md) · [Decision record](recovery/LOCK.md) · [Block results](recovery/results/blocks.csv) · [All original misses](recovery/results/misses.csv)

</details>

<details>
<summary><strong>How the texture check works and where it fails</strong></summary>

[The inference code](recovery/half.py) uses YOLO11n-seg with confidence 0.25 and a non-maximum suppression threshold of 0.70. The [texture check](recovery/retry.py) compares a filtered grayscale image with shifted copies of itself. It measures normalized autocorrelation at offsets of 40–96 original pixels. A peak of at least 0.12 permits the retry. Resizing changes blur and sampling too, so this test cannot isolate why the smaller image helps.

![Five retry policies compared on missed images and background crops](recovery/results/tradeoffs.png)

Grooves, bricks and shadows can also pass the check. All full frames contain paving. To test backgrounds I enlarged one 320 × 180 crop per eligible image, leaving a 12-pixel margin around labeled paving. Detections rose from 41 to 44 on these 312 crops. Separate checks on 300 pavement patches and 155 road images added two and zero detections respectively. Those images lack tactile labels. These tests cannot estimate false stops on a walk.

[All settings](recovery/results/summary.csv) · [Edge errors](recovery/results/edges.csv) · [External images](recovery/results/external.csv) · [Timing](recovery/results/latency.csv)

</details>

<details>
<summary><strong>How to verify the results</strong></summary>

From the recovery directory, run `python3 verify.py` with standard Python to recompute the reported scores from the exported measurements. A second GPU run reproduced the per-image and aggregate tables byte for byte. The CPU run matched every recovery and crop count. Eight original masks differed by one pixel in area.

[Full reproduction instructions](recovery/REPRODUCE.md) · [CPU comparison](recovery/results/cpu_check.csv) · [Rebuild the opening figure](recovery/readme_figure.py)

</details>

Independent study by Hitesh Kumar using the [GuideTWSI authors’ code and data](https://guidedogrobot-tactile.github.io/).
