"""Compare ordinary, continuous, and hard-mask pooling on frozen CoWS models."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
STEP2 = OUT.parent / "step_02_matched_false_alarm"
sys.path.insert(0, str(STEP2))
from export_scores import (
    CAL_SEEDS, COHORTS, FUSION, HELD, RUNS, STEM, TARGET_FPR, TEST_SEEDS,
    ResNet1D, calibrate, cases, checked, create_mask, gated_pool, interpolate,
    margins, masked_input, read_json, test_inputs,
)
from evaluate_roc import roc_at_grid, write_rows

GROUPS = ("A", "B", "H")
CONDITIONS = {"clean": (), "block_40": (410,), "two_blocks_40": (205, 205)}
COVERAGE_CUTOFF = 0.5


def hard_pool(features, observed):
    coverage = F.adaptive_avg_pool1d(observed, features.shape[-1])
    coverage = F.avg_pool1d(coverage, 5, stride=1, padding=2, count_include_pad=False)
    keep = coverage >= COVERAGE_CUTOFF
    fallback = ~keep.any(dim=-1, keepdim=True)
    keep = keep | (fallback & (coverage == coverage.amax(dim=-1, keepdim=True)))
    return (features * keep).sum(dim=-1) / keep.sum(dim=-1), fallback


@torch.inference_mode()
def triplet(model, values, missing, device):
    batches, fallback_total = [], 0
    for start in range(0, len(values), 256):
        chunk = slice(start, start + 256)
        features = torch.from_numpy(values[chunk, None]).to(device)
        observed = torch.from_numpy((~missing[chunk, None]).astype(np.float32)).to(device)
        for layer in STEM:
            features = getattr(model, layer)(features)
        hard, fallback = hard_pool(features, observed)
        pooled = (model.avgpool(features).flatten(1), gated_pool(features, observed), hard)
        batches.append(torch.stack([model.fc(x) for x in pooled], dim=1).cpu().numpy())
        fallback_total += int(fallback.sum().item())
    output = np.concatenate(batches)
    assert np.isfinite(output).all()
    return output, fallback_total


def format_inputs(waves, masks):
    result = []
    for condition, lengths in CONDITIONS.items():
        for seed in TEST_SEEDS if lengths else (None,):
            mask = masks[f"{condition}_{seed}"]
            assert mask.shape == waves.shape and mask.dtype == np.bool_
            if lengths:
                boundaries = np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)
                rows, starts = np.where(boundaries == 1)
                stops = np.where(boundaries == -1)[1]
                np.testing.assert_array_equal(rows, np.repeat(np.arange(len(waves)), len(lengths)))
                np.testing.assert_array_equal((stops - starts).reshape(-1, len(lengths)),
                                              np.tile(lengths, (len(waves), 1)))
                if len(lengths) > 1:
                    assert np.all(starts[1::2] > stops[::2])
            else:
                assert not mask.any()
            result.append((condition, seed, interpolate(masked_input(waves, mask), mask), mask))
    return result


def evaluate(labels, logits, cutoff):
    pred = logits.argmax(axis=-1)
    cm = np.bincount(3 * labels + pred, minlength=9).reshape(3, 3)
    support, tp = cm.sum(axis=1), cm.diagonal()
    positive = labels == 2
    score = margins(logits)
    matched, actual_fpr = roc_at_grid(score, positive, np.array([TARGET_FPR]))
    result = {
        "accuracy_pct": 100 * tp.sum() / len(labels),
        "macro_f1_pct": 100 * np.mean(2 * tp / (support + cm.sum(axis=0))),
        "inner_recall_pct": 100 * tp[2] / support[2],
        "inner_false_alarm_pct": 100 * cm[:2, 2].sum() / support[:2].sum(),
        "matched_10pct_recall_pct": 100 * matched[0],
        "matched_10pct_actual_fpr_pct": 100 * actual_fpr[0],
        "locked_recall_pct": "",
        "locked_fpr_pct": "",
    }
    if cutoff is not None:
        flagged = score > cutoff
        result["locked_recall_pct"] = 100 * flagged[positive].mean()
        result["locked_fpr_pct"] = 100 * flagged[~positive].mean()
    return pred, result


def summarize(rows):
    metrics = list(rows[0])[6:]
    cells = defaultdict(list)
    for row in rows:
        cells[row["cohort"], row["condition"], row["group"]].append(row)
    summary = []
    for (cohort, condition, group), cell in cells.items():
        assert len(cell) == (6 if condition == "clean" else 30)
        answers = {}
        for metric in metrics:
            values = [row[metric] for row in cell if row[metric] != ""]
            answers[metric] = float(np.mean(values)) if values else ""
        summary.append({"cohort": cohort, "condition": condition, "group": group,
                        "paired_runs": len(cell), **answers})
    return summary


def main():
    torch.set_num_threads(4)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    # Reapply stage-2 integrity checks before extending the evaluation to clean and double gaps.
    verified = test_inputs()
    test_data = {}
    for cohort, (folder, prefix) in COHORTS.items():
        with np.load(folder / f"{prefix}test.npz") as data:
            waves, labels, ids = (data[key] for key in ("waves", "labels", "bearings"))
        np.testing.assert_array_equal(labels, verified[cohort][1])
        with np.load(folder / f"{prefix}masks.npz") as masks:
            test_data[cohort] = (format_inputs(waves, masks), labels, ids)

    protocol = read_json(FUSION / "protocol.json")
    stage2_audit = read_json(STEP2 / "replay_and_thresholds.json")
    stage2_thresholds = {(r["support"], r["seed"], r["group"]): r["threshold"]
                         for r in stage2_audit["calibration"]}
    stage2_scores = np.load(STEP2 / "frozen_logits_40pct.npz")
    rows, per_bearing, thresholds, replay, arrays = [], [], [], [], {}
    fallback_counts = defaultdict(int)
    for support in protocol["shared"]["supports"]:
        fold = support["support"]
        path = RUNS / "cross_bearing_data" / str(fold) / "validation.npz"
        with np.load(checked(path, support["input_sha256"][path.name])) as validation:
            cal_waves, cal_y = validation["waves"], validation["labels"]
        cal_cases = list(cases(cal_waves, (
            (seed, create_mask(cal_waves.shape, 410, 40, seed, fold, "contiguous_block"))
            for seed in CAL_SEEDS
        )))
        for seed in protocol["pretraining"]["seeds"]:
            tag = f"{fold}_{seed}"
            sha = support["existing_original_finetuned_weights_sha256"][str(seed)]
            model = ResNet1D.resnet50_1D(num_classes=3)
            weights = checked(HELD / "weights" / f"{tag}.pth", sha)
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            model.eval().to(device)
            cal_logits = np.stack([triplet(model, x, m, device)[0] for _, x, m in cal_cases])
            np.testing.assert_array_equal(cal_logits[:, :, :2], stage2_scores[f"validation_{tag}_logits"])
            arrays[f"validation_{tag}_logits"] = cal_logits
            cutoffs, fpr = calibrate(margins(cal_logits).reshape(-1, 3), np.tile(cal_y, len(CAL_SEEDS)))
            for idx, group in enumerate(GROUPS):
                if group in "AB":
                    assert cutoffs[idx] == stage2_thresholds[fold, seed, group]
                thresholds.append({"support": fold, "seed": seed, "group": group,
                                   "threshold": float(cutoffs[idx]), "validation_fpr": float(fpr[idx])})
            for cohort, (inputs, truth, ids) in test_data.items():
                folder, prefix = COHORTS[cohort]
                cached = stage2_scores[f"{cohort}_{tag}_logits"]
                with np.load(folder / f"{prefix}predictions.npz") as archived:
                    for condition, mask_seed, x, mask in inputs:
                        result, fallback = triplet(model, x, mask, device)
                        fallback_counts[f"{cohort}/{condition}"] += fallback
                        if condition == "block_40":
                            np.testing.assert_array_equal(result[:, :2], cached[list(TEST_SEEDS).index(mask_seed)])
                        if condition == "clean":
                            clean_pred = result.argmax(axis=-1)
                            assert (clean_pred == clean_pred[:, :1]).all()
                        arrays[f"{cohort}_{tag}_{condition}_{mask_seed}"] = result
                        for i, group in enumerate(GROUPS):
                            pred, metrics = evaluate(truth, result[:, i],
                                                     cutoffs[i] if condition == "block_40" else None)
                            if group in "AB":
                                held_name = ("linear", "coverage_pool")[i]
                                key = (f"{tag}_{condition}_{mask_seed}_{held_name}" if cohort == "Paderborn"
                                       else f"{fold}_ottawa_{seed}_{condition}_{mask_seed}_{group}")
                                np.testing.assert_array_equal(pred, archived[key])
                                replay.append(len(pred))
                            identifiers = {"cohort": cohort, "condition": condition, "support": fold,
                                           "seed": seed, "group": group}
                            rows.append({**identifiers, "mask": mask_seed, **metrics})
                            for bearing in np.unique(ids):
                                subset = ids == bearing
                                per_bearing.append({**identifiers, "mask": mask_seed, "bearing": bearing,
                                                    "true_class": int(truth[subset][0]),
                                                    "recall_pct": 100 * (pred[subset] == truth[subset]).mean()})
            print(f"Verified support {fold}, seed {seed} ({device})", flush=True)
    stage2_scores.close()
    assert len(rows) == 396 and len(replay) == 264
    means = summarize(rows)
    write_rows(OUT / "paired_runs.csv", rows)
    write_rows(OUT / "pooled_metrics.csv", means)
    write_rows(OUT / "per_bearing_recall.csv", per_bearing)
    np.savez_compressed(OUT / "frozen_pooling_logits.npz", **arrays)
    audit = {"device": str(device), "torch": torch.__version__, "coverage_cutoff": COVERAGE_CUTOFF,
             "fallback_test_windows": dict(fallback_counts), "archive_prediction_rows": len(replay),
             "archive_window_predictions": sum(replay), "archive_mismatches": 0,
             "clean_groups_agree": True, "calibration": thresholds}
    (OUT / "pooling_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"All {sum(replay):,} A/B window predictions matched archived labels.", flush=True)


if __name__ == "__main__":
    main()
