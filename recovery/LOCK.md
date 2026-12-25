# Decision before opening the reserved comparison

SELECTION.md chose **gated** (reflection at 0.25). On 321 validation frames the 0.25 and 0.10 variants recovered 10 and 16 of 38 empty masks at IoU ≥ 0.5 respectively. The latter added six triggers on 84 eligible background crops versus four at 0.25, so it failed the no-extra-trigger rule. Retain the original comparison and report all settings.

**Secondary candidate prompted by validation.** The original 0.25 reflected retry had four errors over 20 pixels in 13 extra masks and four new background triggers. Its controls included a 320-pixel retry without a border. With the identical texture check, this control recovered 12/38 in validation, 20/87 on development, with no new background masks and no errors over 20 pixels on either sample. Treat **checked_small320** as a separate, validation-informed alternative. It uses one extra call, runs at half linear resolution and uses the original confidence 0.25. Its implementation in half.py calls the same functions used in the offline evaluator. Evaluate both candidates and the original controls on the reserved blocks exactly once for selection purposes. Subsequent verification and latency runs use fixed rules.

If one of these two is worth sharing, prefer a method meeting the original targets (25% recovery and +2 points) with fewer extra background triggers, then fewer new errors over 20 pixels, then more useful recoveries. Describe any trade-off. Do not promote other ablations to primary based on the reserved scores. Keep the crop and external analyses separate.

Report the number of recoveries with the reference row **below 358 in numerical index** (strictly less than 358 of 0–359) separately. Most references in the earlier pilot extended to the bottom two rows. Agreement there can look strong even if internal boundary localization is poor. Also report the signed direction of large errors. Use real RGB only. No temporal or physical stopping claims.

