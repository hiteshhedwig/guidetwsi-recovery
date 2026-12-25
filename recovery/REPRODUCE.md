# Reproducing the GuideTWSI retry

All commands here run inside the `recovery/` directory of the extracted bundle. The bundle includes code, evaluation records and a visual inspection sample. It omits the checkpoint, full datasets and raw prediction caches. An internet connection is needed to fetch inputs. The HTML explorer and score verifier work offline.

## Verify the archived run

Use a normal Python 3.8+ interpreter with assertions enabled. The first command checks every packaged file except the manifest itself. The second recomputes the reported measures from integer pixel counts without PyTorch or the dataset.

```bash
(cd .. && sha256sum --check --quiet SHA256SUMS)
python3 verify.py
```

The verifier checks split membership, input counts, agreement with the earlier baseline export, untouched masks via the timed direct calls, texture decisions, every recorded ablation, omission of each block, timings and two external tables. The raw measurements include per-image digests. Checksums capture the recorded files and choices. They cannot independently prove when a decision was made.

## Try one frame

Use the tested Python 3.9.19 environment or a compatible Python interpreter. PyTorch should match the host. These commands install the CPU build in a fresh environment. The archived GPU run used the cu126 build of the same versions. The local CPU test used that build with CPU selected explicitly.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r ../requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python demo.py --frame 860 --fetch --cpu
```

For frame 860 the original prediction was empty. The texture score was 0.53267. The retry returned 114,108 pixels, IoU 0.956893, with the last row at 197 vs the reference at 195. Try `python demo.py --frame 1206 --fetch --cpu` for the 42-pixel overshoot. The first command fetches about 13 MB of model and dataset bytes. Package downloads are separate. Network proxies must support HTTP byte ranges. A mismatch in the public archive version or checkpoint digest aborts the fetch.

To integrate into an existing inference script, keep `half.py` and `retry.py` together. The minimum input is one 640 × 360 BGR uint8 image and an already loaded Ultralytics model. The output is a 360 × 640 boolean array.

```python
from half import segment
mask = segment(net, camera_bgr, device="cpu")
```

## Full experiment

Use a separate working copy. These commands replace local result tables. Allow about 250 MB of input cache beyond the environment, or roughly 500 MB with the optional earlier pilot. The 44.65 GB Kaggle archive is accessed by individual ZIP byte ranges. The input script validates the ZIP directory and member CRCs, and the model is checked against a fixed SHA-256 before loading. The external script validates individual Git blob IDs. Both fetchers can reuse their caches.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python ../inputs.py
python pavements.py
python test_mapping.py
python evaluate.py dev validation
python measurements.py
python evaluate.py comparison gap pavements roads
python report.py
python bench.py --rounds 3
python cpu_check.py
python verify.py --local
python examples.py
python figures.py
python viewer.py
```

The CPU check is a second direct run against the masks recorded in the timing pass. On a CPU-only machine, this checks repeatability on that machine. The local flag still verifies all within-run metrics and mask decisions, but reports drift from the earlier GPU pilot rather than requiring exact equality with that earlier run. Keep the strict default for the original archive. The saved hashes, records and viewer data are specific to the archived run.

**Recorded repeatability.** I unpacked the original verified byte ranges again, loaded the checkpoint in a separate working directory without the original prediction cache, and repeated all six input groups on the GPU. The six per-input exports and six summary tables matched byte for byte. The CPU check below used the same PyTorch installation with CPU selected explicitly. Both paths matched 1,363 of 1,371 GPU masks exactly. The same eight original masks differed in area by one pixel with no row change. All recovered masks matched. The CPU check gave 80.5351% → 84.5068% mean IoU, the same 46 recoveries and 41 → 44 crop flags.

The comparison code always evaluates the recorded variants. The archived choice is checked against the validation rule. If another platform yields different selection counts, inspect the raw CSVs before updating the recorded conclusion. Full inference uses the first CUDA device when available. For CPU-only machines it falls back to CPU. Batch size is one. The saved [environment](results/environment.json) records the GPU and library versions. Floating-point differences across environments can affect near-threshold masks. Timing is machine dependent and excluded from exact rerun comparisons.

The HTML and PDF narratives describe the archived measurements, including the specific latency run. The figures read the archived frame IDs. To rebuild the PDF, run `python3 note.py` using ReportLab (tested with 3.5.34) and the Lato fonts in `/usr/share/fonts/truetype/lato`. To rerun the optional older baseline and compare every original mask against the independent central-crop implementation, run `python ../pilot.py` after fetching the inputs and before `evaluate.py`. The older plan applies only to that pilot.

## What was fixed

- [Split](split.csv) has 36 contiguous ID blocks. A seeded shuffle within every six allocates 670 development, 321 validation and 1,059 comparison frames after removing eight frames on each side of boundaries between different roles. Those 416 gaps enter only the pooled summary. The dataset lacks verified independent traversal labels.
- [Protocol](PROTOCOL.md) defines a useful recovery as changing an empty original to foreground IoU ≥ 0.5. An incorrect nonempty mask still scores by its actual intersection and union. Every full frame is positive. The original pilot already scored the public test set. The new comparison uses different blocks for development and checks within that dataset.
- [Selection](SELECTION.md) compares reflected retries with and without a texture check. Validation favored keeping 0.25. [Decision record](LOCK.md) keeps that primary evaluation and identifies the half-resolution alternative after validation, before scoring the comparison. The latter met both targets, with fewer new crop triggers and more recoveries. The reflected method had fewer large row errors on the comparison. These were internal decision records, with no external preregistration.
- The earlier exploratory utilities `explore.py`, `texture.py`, `screen.py` and `prescreen.py` are development diagnostics. They used approximate threshold sweeps and an earlier mask-restoration function. The scored pipeline is entirely in `evaluate.py`, `retry.py` and `half.py`. The initial common helper in `history/` shows the empty-result handling before the additional zero-length check. To inspect early screens use `python explore.py`, then `python screen.py`, then `python prescreen.py`. They require the pilot frame counts shipped in the parent directory.
- All final methods use Ultralytics 8.3.163, PyTorch 2.7.0, RGB input supplied as OpenCV BGR, NMS IoU 0.70, rectangular stride padding, full precision and non-retina masks. The baseline uses union of masks. At input 640 the output is 384 rows with 12 artificial rows at each end. At 320 it is 192 rows with 6 at each end. After removing the actual integer padding, resize bilinearly with align_corners false and threshold above 0.5. The mapping test also checks 416, 512 and the asymmetric border case. The direct method avoids the reflected image entirely.
- For the check, downsample to 160 × 90 and convert to grayscale. Subtract Gaussian blurs with standard deviations 0.7 and 2.4. Divide by the square root of the locally smoothed squared difference (standard deviation 4) plus 4 under the root. For offset d, sum the products of each pair of valid samples separated by d. Divide by the total squared signal energy, floored at 1. No wrapping. Use the highest score at Euclidean offsets from 10 to 24 grid pixels inclusive. The 0.12 threshold was selected on development frames. A single strong displacement can result from parallel grooves as well as domes.
- A 320 × 180 crop is eligible only when its rectangle has no intersection with the label dilated by a 25 × 25 square. Take the first valid crop in raster order, upsample bilinearly to 640 × 360, and count any nonempty mask. Only the crop selection uses the label. The detector takes no mask, ID or earlier frame as input. Crops are a stress test with different scale and selection from a natural negative sequence.

## Read the exports

| File | Interpretation |
|---|---|
| [comparison.csv](results/comparison.csv) | One row per full frame or eligible background crop. Each method records area, intersection and last occupied row. Empty rows use −1. Texture is −1 if the first prediction was nonempty. Coordinates are zero-based. |
| [summary.csv](results/summary.csv) | Paired per-frame foreground IoU, mean pixel recall, coverage, errors and crop counts. The pooled group includes all four roles. |
| [misses.csv](results/misses.csv) | Per-arm IoU and signed row difference for all initial misses. Positive is lower on the image. |
| [edges.csv](results/edges.csv) | Error on all new masks, split at reference row 358. Missing edges are excluded. |
| [blocks.csv](results/blocks.csv) and [omit_block.csv](results/omit_block.csv) | Individual comparison blocks and pooled scores with each block withheld in turn. |
| [latency_frames.csv](results/latency_frames.csv) | Three alternating, paired calls per input with warmup and GPU synchronization. Model inference, host transfers, checks and mask restoration are timed. Input decoding, scoring and logging are outside timing. |
| [cpu_check.csv](results/cpu_check.csv) | Digests, agreement indicators and per-mask measurements from a separate CPU run of both methods. |
| [external.csv](results/external.csv) | Total flags and incremental flags on each separate source. Source images are not bundled. |

In the raw CSVs, `base` is the original arm. `low10` and `low05` use confidence 0.10 and 0.05 on the original RGB image, with all masks combined. `top10` retains just the highest-confidence valid mask. `small320`, `small416` and `small512` use the named input width, `gray` adds constant padding and `mirror` reflects the border. `checked_` applies the texture check, with the shorter name `gated` for checked reflection. `checked_small320` is the recommended configuration. Appending `10` to a size or border variant means retry confidence 0.10. The candidates keep the highest-confidence nonempty central mask. All arms keep an existing first detection.

## Sources

- Hwang et al., [GuideTWSI, ICRA 2026](https://arxiv.org/abs/2603.07060). The [model repository](https://github.com/DARoSLab/GuideTWSI/tree/953197f0bbd43a51e521dbbc5cf2923207f25888) and [dataset](https://www.kaggle.com/datasets/guidedogrobot/guidetwsi) are retrieved separately. Inputs in the inspection sample are attributed to the authors. The direct baseline is an independent run with aligned masks, distinct from the paper's Table III result.
- [Deep Pavements](https://github.com/kauevestena/deep_pavements_dataset/tree/0a523b4727a3e9f6240c7a6e00e195295b5d3e48). The [manifest](pavements.csv) selects the first 50 paths sorted by the SHA-256 of `daros2027/` plus path per category across six surface classes. Many samples are small texture patches. Their median height was 104 pixels.
- Shi et al., *Automatic Road Crack Detection Using Random Structured Forests* (2016), and Cui et al., *Pavement Distress Detection Using Random Decision Forests* (2015). [CrackForest](https://github.com/cuilimeng/CrackForest-dataset/tree/ed57c2d96754e6c7d105805cd29aeeb3a799f267) is for noncommercial research. The [manifest](roads.csv) includes all 155 JPEGs in the pinned image folder, with no dependence on crack annotations. Both external sources use a centered 16:9 region resized to 640 × 360. Neither is labeled for tactile paving. Use the original source and software terms for any reuse.
