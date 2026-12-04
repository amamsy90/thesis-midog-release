# Neuroendocrine target cases and results already inspected

30 October 2026 (Asia/Dubai). Record of which target cases and results have already been inspected. Times are in Asia/Dubai (UTC+4). Laptop file times and commit times were recorded in UTC-6 and were converted. Case IDs are MIDOG++ file names from data/manifest.csv.

## Main point

- All 55 neuroendocrine cases (350.tiff to 404.tiff) were evaluated with M0 in Week 3, and the per-domain results were seen before the case-level split was fixed.
- Weeks 4 to 6 also used neuroendocrine test cases and labelled mitoses from cases that are now in the test set.
- The split does not use any model result. It uses only the per-case mitosis counts from the manifest and seed 42 (scripts/make_target_split.py). It was first generated on 25 October 2026 and the final file is identical (same checksum of the summary CSV).
- So the 30 test cases are not unseen in the strict sense. They were never used to choose a threshold, a setting or a method in the B0 to B3 and M runs.

## The split (data/splits/target_neuroendocrine_case_split.json)

- Test, 30 cases, 308 mitoses: 350, 352, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 371, 372, 375, 376, 378, 383, 384, 386, 388, 390, 394, 395, 396, 398, 399, 400, 404.
- Pool, 25 cases, 331 mitoses: 351, 353, 365, 366, 367, 368, 369, 370, 373, 374, 377, 379, 380, 381, 382, 385, 387, 389, 391, 392, 393, 397, 401, 402, 403.
- Pool cases 369 and 403 are not in any draw up to K = 10.

## Timeline of what was looked at

| When (Asia/Dubai) | Work | Neuroendocrine cases | What was seen |
|---|---|---|---|
| 15 Oct 2026, about 20:00 | Week 2 frozen UNI and UNI2-h patch classifier | All patches of all 55 cases (held-out domain) | Patch-level F1, AUROC and AUPRC for the domain |
| 16 Oct 2026, 07:42 to 10:15 | Week 3 M0 leave-one-domain-out | All 55 cases, 639 mitoses | F1 0.646, AP 0.706 for the domain; detections saved in outputs/m0/neuroendocrine_tumor/test_dets.pkl |
| 16 Oct 2026, about 17:00 | Week 4 few-shot correction pilots | Test on the held-out cases; support mitoses from the cases listed below | Domain-level F1 and AP per method |
| 16 to 17 Oct 2026 | Week 5 fine-tuning pilot and Week 6 comparison | 50 of 55 cases (all except 360, 364, 370, 383, 400); same support cases | Domain-level F1, AP and FP per case per method |
| 20 Oct 2026, 22:17 | Week 7 overlays (outputs/overlays_week7) | Case 352 (a test case), one hard-negative crop | One overlay image |
| 27 to 28 Oct 2026 | Official-style evaluation, radius re-evaluation and own RetinaNet | All 55 cases | Domain-level F1 and AP at 25 and 30 pixels; official evaluate.py on 55 images |
| 29 Oct 2026, 21:26 | B0 and B1 | 30 test cases for results; pool draws for thresholds | Test F1 and AP per K and draw, oracle F1 for diagnosis only |
| 29 Oct 2026, 21:55 | B2 | Same | Same, plus drift on the 45 source validation cases |
| 29 Oct 2026, 23:41 | B3 | Same | Same |
| 30 Oct 2026, 22:41 | Correction model M | Same; anchor on source training cases | Same |

Week 4 to 6 support cases (annotation-level files data/splits/fewshot/neuroendocrine_tumor_K*_seed*.json, removed from the package and kept in git history, commit 2d025d7):

- K = 1: 364 (seed 0), 353 (seed 1), 403 (seed 2).
- K = 5 and K = 10 across seeds 0 to 2: 353, 361, 362, 363, 364, 365, 375, 376, 378, 379, 383, 395, 400, 402, 403, 404.
- Of these, 11 are now test cases (361, 362, 363, 364, 375, 376, 378, 383, 395, 400, 404) and 5 are pool cases (353, 365, 379, 402, 403).
- This is the annotation-level leak that the case-level split removes. Those results are history only (docs/PROTOCOL.md).

Week 7 overlays also include other domains: breast 043, mast cell tumour 341, lung 231 (hard negative) and 242 (mitosis), and melanoma 535. Only two lung overlay images are in outputs/overlays_week7, not three. Please check whether a third lung overlay exists elsewhere.

## Draws used by B0 to B3 and M

Labels for adaptation and thresholds come only from these pool cases. Results are reported only on the 30 test cases. Budgets are nested inside each draw.

| Draw | K = 1 | K = 2 adds | K = 5 | K = 10 |
|---|---|---|---|---|
| 0 | 351 | 379 | 351, 377, 379, 385, 387 | 351, 374, 377, 379, 380, 382, 385, 387, 389, 401 |
| 1 | 377 | 397 | 367, 368, 377, 397, 401 | 367, 368, 373, 377, 380, 381, 385, 397, 401, 402 |
| 2 | 370 | 351 | 351, 365, 370, 382, 391 | 351, 365, 367, 368, 370, 379, 382, 391, 392, 401 |
| 3 | 397 | 393 | 366, 392, 393, 397, 401 | 353, 366, 368, 377, 380, 392, 393, 397, 401, 402 |
| 4 | 385 | 389 | 353, 380, 385, 389, 393 | 353, 367, 368, 380, 385, 389, 391, 392, 393, 402 |

- Mitoses in the labelled cases at K = 1, 2, 5, 10: draw 0 has 4, 8, 18, 69; draw 1 has 5, 5, 27, 151; draw 2 has 1, 5, 22, 54; draw 3 has 0, 0, 29, 207; draw 4 has 4, 19, 87, 208.
- Draw 3 has no mitoses at K = 1 and K = 2. It falls back to the source validation threshold.
- Source drift for B2, B3 and M was measured on the 45 source validation cases of the neuroendocrine fold. M's penalty uses the source training cases of that fold. No neuroendocrine case is in either set.
- Oracle thresholds on the 30 test cases were computed for every method. They were seen, but they are diagnostic only and were not used to choose anything.

## Patient independence

- The MIDOG++ metadata on the laptop has no patient field. I checked data/manifest.csv, the COCO file data/raw/annotations/MIDOG++.json (image fields: file_name, id, width, height, tumor_type, license), third_party/MIDOGpp/databases/MIDOG++.sqlite (Slides table: uid, filename, width, height, directory, uuid, exactImageID, EXACTUSER; the extra fields are empty) and third_party/MIDOGpp/datasets_xvalidation.csv (Slide, Dataset, Tumor, Scanner, Origin, Species).
- All 55 neuroendocrine cases have the same scanner (Hamamatsu XR) and origin (UMC Utrecht). In datasets_xvalidation.csv, 43 are marked train and 12 test in the MIDOG++ paper's own split, which I do not use.
- So patient independence cannot be verified. Each case is treated as a separate patient. This is an assumption and is written in the split file.
