# SIPGP bearing-diagnosis experiments

This repository contains the experiment artifacts for *Bearing Fault Diagnosis
With Known Vibration Signal Gaps: A Paired Evaluation of Coverage-Weighted
Pooling*. It evaluates gap-aware pooling (GP) and segment-independent
projection (SIP) using a CoWS encoder, prepared vibration windows, and known
observation masks. The comparisons use matched inputs and distinguish the
original decision rule from validation-locked and test-ROC operating points.

## Repository layout

| Path | Contents |
| --- | --- |
| `Data/Bearing/load0.pkl` | CoWS's Paderborn source file used for pretraining |
| `batch_study/cross_bearing_data/` and `fusion_new_data/` | Prepared Paderborn support splits and development test panels, with recording manifests |
| `batch_study/results_cross_bearing_pretrain/` | Six standard and SIP encoder checkpoints, training metadata |
| `batch_study/results_missing_final/` | Paderborn holdout inputs, masks, six standard-projection fine-tuned models, and archived predictions |
| `batch_study/results_attention_pool_fusion/` | Paderborn A/B/C/D results, six SIP fine-tuned models, and Ottawa inputs, masks, and results under `revalidation/` |
| `paper_results/` | Main results and plot data, false-alarm analysis, ROC and locked operating points, hard-mask and shifted-weight controls |

Each Paderborn fit uses 15 labeled training windows before augmentation.
The Paderborn holdout contains six separate physical bearings, and the
Ottawa set contains 15 bearings used for external testing. Raw download
archives are available from the data providers. The manifests identify the
recordings and preserve checksums. The prepared inputs in this repository
support result verification without downloading those full archives.

## Verify the archived results

Run from the repository root with Python 3.11 or newer. The archive
verification requires NumPy and uses the saved predictions.

```sh
python -m pip install numpy
python paper_results/verify.py
```

The verifier checks prepared input and checkpoint hashes, recomputes the
classification metrics from the per-window predictions, and compares them
with `paper_results/All_verified_scores.csv`. The ROC, hard-mask, and
shifted-weight directories contain the saved analysis inputs and scripts.
Install `requirements.txt` to use the model replay scripts. For replay,
preserve the directory structure and use a copy of this checkout because
the historical scripts write outputs alongside the corresponding archives.
The prepared Ottawa set is evaluated directly with the Paderborn-fitted
models. The supplied model states are loaded as weights.

## Attribution

The encoder and original training code are based on
[CoWS](https://github.com/Xiaohan-Chen/CoWS)
([paper](https://doi.org/10.1109/TETCI.2026.3654383)). The upstream MIT
license is in [LICENSE](LICENSE). The bearing recordings are from the
[Paderborn Bearing DataCenter](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter)
and [UORED-VAFCLS v5](https://doi.org/10.17632/y2px5tg92h.5).
Data remain subject to their source terms.
