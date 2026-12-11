"""Replay the frozen CoWS A/B pairs at 40% single-gap missingness."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


OUT = Path(__file__).resolve().parent
RUNS = OUT.parents[1] / "batch_study"
HELD = RUNS / "results_missing_final"
FUSION = RUNS / "results_attention_pool_fusion"
OTTAWA = FUSION / "revalidation"
TEST_SEEDS = range(120201, 120206)
CAL_SEEDS = range(131201, 131206)
TARGET_FPR = 0.10
CONDITION = "block_40"
COHORTS = {"Paderborn": (HELD, ""), "Ottawa": (OTTAWA, "ottawa_")}
sys.path.insert(0, str(RUNS))
from cross_bearing_evaluate import ResNet1D
from missing_pool_pilot import STEM, create_mask, gated_pool, interpolate, masked_input


def checked(path, checksum):
    with path.open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == checksum, path
    return path


def read_json(path):
    return json.loads(path.read_text())


def cases(waves, masks):
    for seed, missing in masks:
        assert missing.dtype == np.bool_ and missing.shape == waves.shape
        np.testing.assert_array_equal(missing.sum(axis=1), 410)
        starts = missing & ~np.pad(missing[:, :-1], ((0, 0), (1, 0)))
        np.testing.assert_array_equal(starts.sum(axis=1), 1)
        yield seed, interpolate(masked_input(waves, missing), missing), missing


@torch.inference_mode()
def logits(model, values, missing, device):
    batches = []
    for start in range(0, len(values), 256):
        chunk = slice(start, start + 256)
        features = torch.from_numpy(values[chunk, None]).to(device)
        observed = torch.from_numpy((~missing[chunk, None]).astype(np.float32)).to(device)
        for layer in STEM:
            features = getattr(model, layer)(features)
        a = model.fc(model.avgpool(features).flatten(1))
        b = model.fc(gated_pool(features, observed))
        batches.append(torch.stack((a, b), dim=1).cpu().numpy())
    result = np.concatenate(batches)
    assert np.isfinite(result).all()
    return result


def margins(score):
    return score[..., 2].astype(np.float64) - score[..., :2].max(axis=-1)


def calibrate(margin, labels):
    """Strict > with a boundary at the first disallowed negative score."""
    negatives = np.sort(margin[labels != 2], axis=0)[::-1]
    k = int(np.floor(TARGET_FPR * len(negatives)))
    thresholds = negatives[k]
    fpr = (negatives > thresholds).mean(axis=0)
    assert (fpr <= TARGET_FPR).all()
    return thresholds, fpr


def test_inputs():
    held = read_json(HELD / "config.json")
    for filename, field in (("test.npz", "test_sha256"), ("masks.npz", "masks_sha256")):
        checked(HELD / filename, held[field])
    ext = read_json(OTTAWA / "ottawa_verification.json")["data_and_run_sha256"]
    for name in ("ottawa_predictions.npz", "ottawa_masks.npz", "ottawa_prepared.json"):
        checked(OTTAWA / name, ext[name])
    checked(OTTAWA / "ottawa_test.npz", read_json(OTTAWA / "ottawa_prepared.json")["sha256"])
    result = {}
    for name, (folder, prefix) in COHORTS.items():
        with np.load(folder / f"{prefix}test.npz") as data:
            waves, labels, ids = (data[k] for k in ("waves", "labels", "bearings"))
        maskfile = folder / f"{prefix}masks.npz"
        with np.load(maskfile) as masks:
            inputs = list(cases(waves, ((s, masks[f"{CONDITION}_{s}"]) for s in TEST_SEEDS)))
        result[name] = (inputs, labels, ids)
    return result


def main():
    torch.set_num_threads(4)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    protocol = read_json(FUSION / "protocol.json")
    preloaded = test_inputs()
    arrays = {}
    for cohort, (_, labels, ids) in preloaded.items():
        arrays[f"{cohort}_labels"] = labels
        arrays[f"{cohort}_bearings"] = ids

    audit = {"runtime": {"torch": torch.__version__, "numpy": np.__version__, "device": str(device)},
             "target_fpr": TARGET_FPR, "calibration_masks": list(CAL_SEEDS),
             "test_masks": list(TEST_SEEDS), "calibration": [], "replay": []}
    for support in protocol["shared"]["supports"]:
        fold = support["support"]
        path = RUNS / "cross_bearing_data" / str(fold) / "validation.npz"
        with np.load(checked(path, support["input_sha256"][path.name])) as data:
            waves, labels = data["waves"], data["labels"]
        cal_inputs = list(cases(waves, (
            (s, create_mask(waves.shape, 410, 40, s, fold, "contiguous_block"))
            for s in CAL_SEEDS
        )))
        arrays[f"validation_{fold}_labels"] = labels
        for seed in protocol["pretraining"]["seeds"]:
            tag = f"{fold}_{seed}"
            weight = HELD / "weights" / f"{tag}.pth"
            sha = support["existing_original_finetuned_weights_sha256"][str(seed)]
            model = ResNet1D.resnet50_1D(num_classes=3)
            state = torch.load(checked(weight, sha), map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.eval().to(device)
            cal_preds = np.stack([logits(model, x, m, device) for _, x, m in cal_inputs])
            arrays[f"validation_{tag}_logits"] = cal_preds
            repeated_labels = np.tile(labels, len(CAL_SEEDS))
            cutoffs, fpr = calibrate(margins(cal_preds).reshape(-1, 2), repeated_labels)
            for group, cutoff, rate in zip("AB", cutoffs, fpr):
                audit["calibration"].append({"support": fold, "seed": seed, "group": group,
                                             "threshold": float(cutoff), "fpr": float(rate)})
            for cohort, (inputs, truth, _) in preloaded.items():
                folder, prefix = COHORTS[cohort]
                with np.load(folder / f"{prefix}predictions.npz") as archived:
                    replayed = []
                    for mask_seed, x, mask in inputs:
                        pred = logits(model, x, mask, device)
                        replayed.append(pred)
                        keys = (
                            [f"{tag}_{CONDITION}_{mask_seed}_{m}" for m in ("linear", "coverage_pool")]
                            if cohort == "Paderborn" else
                            [f"{fold}_ottawa_{seed}_{CONDITION}_{mask_seed}_{m}" for m in "AB"]
                        )
                        for g, key in enumerate(keys):
                            got, expected = pred[:, g].argmax(axis=-1), archived[key]
                            mismatch = got != expected
                            top2 = np.sort(pred[mismatch, g], axis=-1)[:, -2:]
                            audit["replay"].append({
                                "cohort": cohort, "support": fold, "seed": seed, "mask": mask_seed,
                                "group": "AB"[g], "windows": len(truth),
                                "mismatches": int(mismatch.sum()),
                                "max_top2_margin_of_mismatch": float(
                                    np.diff(top2, axis=1).max(initial=0)
                                ),
                            })
                        np.testing.assert_array_equal(margins(pred) > 0, pred.argmax(-1) == 2)
                arrays[f"{cohort}_{tag}_logits"] = np.stack(replayed)
            print(f"Replayed and calibrated support {fold}, seed {seed} ({device})", flush=True)
    np.savez_compressed(OUT / "frozen_logits_40pct.npz", **arrays)
    (OUT / "replay_and_thresholds.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("Archive replay mismatch count:", sum(row["mismatches"] for row in audit["replay"]), flush=True)


if __name__ == "__main__":
    main()
