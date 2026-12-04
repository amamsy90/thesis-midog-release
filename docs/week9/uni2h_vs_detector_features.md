# UNI2-h features and fixed-detector features

30 October 2026 (Asia/Dubai), updated 1 November 2026. This note explains how the proposed UNI2-h features relate to the original plan to use features from the fixed detector.

## What the original plan said

- The idea sheet asks for a small correction model that uses features from the fixed source detector. The goal is to separate mitotic candidates from hard non-mitotic candidates while staying close to the source model.
- The proposal draft describes a small residual correction model on frozen detector features, "optionally augmented with pathology foundation-model embeddings". It treats UNI as optional, not required, and names the foundation-model stream as an ablation (F-FM and F-both).

## Where UNI2-h came in (earlier pilots)

- Week 2: frozen UNI and UNI2-h features with a linear or small MLP classifier on pre-cut patches, under leave-one-domain-out. This was a patch-level sanity check, not a detection result. Macro AUROC with logistic regression was 0.896 for UNI2-h and 0.848 for UNI.
- Week 4: for each M0 candidate two feature streams were cached. F-det is the 1024-dimension box-head feature of the frozen M0 detector. F-FM is the 1536-dimension UNI2-h feature of a 224 pixel patch centred on the candidate. The correction head was tried on F-det, F-FM and both. No version beat M0.
- Week 6: the anchored correction models CM-A (detector features plus UNI2-h) and CM-B (UNI2-h only) also did not beat M0.
- Weeks 4 and 6 used the old annotation-level support sets, where labelled mitoses came from cases that were also test cases. That protocol is superseded (docs/PROTOCOL.md), so these results are history only and are not used to choose a method.
- The pilot code and write-ups for Weeks 2, 4, 5 and 6 were removed from the submission package because they depend on the leaky support sets or on the old patch pipeline. They are kept in git history. The last commit that contains them is 2d025d7.
- The Week 8 technical note called UNI2-h "the main model" among the two foundation models installed. The Week 9 notes then said the correction model "will use features from the frozen UNI2-h model". That sentence was out of date and is corrected in the Week 9 notes.

## What the correction model uses now

- The Week 10 correction model M uses only the frozen M0 detector. It takes the 1024-dimension box-head (TwoMLPHead) feature of each candidate box plus the logit of the M0 score, so 1025 inputs.
- A small network (1025 to 64 to 1, last layer starting at zero) adds a correction to the M0 logit. A penalty keeps the correction near zero on source training cases.
- No UNI2-h features are used in M. Source: src/midog_thesis/correction.py, scripts/run_correction_model.py and docs/results/correction/neuroendocrine_tumor_m0.md.
- This matches the original idea sheet, which asked for features from the fixed detector.
- M ran before the supervisor feedback and is preliminary.

## How UNI2-h could be used later

- UNI2-h could be an optional later ablation: the same correction model with detector features, UNI2-h features, or both, on the same case split, draws and fixed settings.
- This would only be done if the supervisor agrees, because the next experiment was to stay on the unchanged detector and target-label threshold adjustment.
- The UNI2-h weights are gated on Hugging Face under a non-commercial licence (CC-BY-NC-ND 4.0). They are cached on the laptop and must not be put in the repository.
