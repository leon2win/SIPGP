"""Verify the final manuscript tables against archived predictions and scores."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent / "batch_study"
HELD = RUNS / "results_missing_final"
FUSION = RUNS / "results_attention_pool_fusion"
EXTERNAL = FUSION / "revalidation"
METRICS = ("accuracy", "macro_f1", "inner_recall", "inner_false_alarm")


def labels_at(path):
    with np.load(path) as data:
        return data["labels"]


def verify_runs(rows_path, predictions_path, key_fields, label_lookup, expected_count):
    rows = json.loads(rows_path.read_text())
    scores = defaultdict(list)
    clean = defaultdict(dict)
    with np.load(predictions_path) as store:
        assert len(rows) == len(store.files) == expected_count
        seen = set()
        for row in rows:
            key = "_".join(str(row[field]) for field in key_fields)
            assert key not in seen, key
            seen.add(key)
            y = label_lookup(row)
            pred = store[key]
            assert len(y) == len(pred)
            cm = np.bincount(3 * y + pred, minlength=9).reshape(3, 3)
            np.testing.assert_array_equal(cm, row["confusion"])
            tp = cm.diagonal()
            recall = tp / cm.sum(axis=1)
            results = {
                "accuracy": tp.sum() / cm.sum(),
                "macro_f1": np.mean(2 * tp / (cm.sum(axis=0) + cm.sum(axis=1))),
                "inner_recall": recall[2],
                "inner_false_alarm": cm[:2, 2].sum() / cm[:2].sum(),
            }
            np.testing.assert_allclose(recall, row["recall"], rtol=0, atol=1e-12)
            for metric, value in results.items():
                if metric in row:
                    np.testing.assert_allclose(value, row[metric], rtol=0, atol=1e-12)
            mode = row.get("group", row.get("method"))
            scores[row["scenario"], mode].append(results)
            if row["scenario"] == "clean":
                identity = tuple(row[field] for field in key_fields[:-1])
                clean[identity][mode] = pred
        for group in clean.values():
            for ordinary, weighted in (("A", "B"), ("C", "D"), ("linear", "coverage_pool")):
                if ordinary in group:
                    np.testing.assert_array_equal(group[ordinary], group[weighted])
    return {key: {m: 100 * mean(row[m] for row in group) for m in METRICS}
            for key, group in scores.items()}


def read_scores():
    held_y = labels_at(HELD / "test.npz")
    ottawa_y = labels_at(EXTERNAL / "ottawa_test.npz")
    development_y = {fold: labels_at(FUSION.parent / "cross_bearing_data" / str(fold) / "test.npz")
                     for fold in (0, 1)}
    common_y = labels_at(FUSION.parent / "fusion_new_data" / "test.npz")
    group_key = ("support", "panel", "model_seed", "scenario", "mask_seed", "group")
    held = verify_runs(HELD / "results.json", HELD / "predictions.npz",
                       ("support_set", "model_seed", "scenario", "mask_seed", "method"),
                       lambda row: held_y, 224)
    development = verify_runs(FUSION / "stage2_results.json", FUSION / "stage2_predictions.npz",
                              group_key, lambda row: common_y if row["panel"] == "extra"
                              else development_y[row["support"]], 288)
    ottawa = verify_runs(EXTERNAL / "ottawa_results.json", EXTERNAL / "ottawa_predictions.npz",
                         group_key, lambda row: ottawa_y, 286)
    return {"Paderborn held-out": held, "Paderborn development": development,
            "Ottawa external": ottawa}



def check_sha(path, expected):
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch: {path}")


def check_inputs():
    config = json.loads((HELD / "config.json").read_text())
    for file, key in (("test.npz", "test"), ("masks.npz", "masks"),
                      ("protocol.json", "protocol"), ("manifest.json", "manifest")):
        check_sha(HELD / file, config[f"{key}_sha256"])
    for file, sha in config["inputs_sha256"].items():
        check_sha(RUNS / file, sha)
    for seed, sha in config["pretrain_sha256"].items():
        check_sha(RUNS / f"results_cross_bearing_pretrain/wave_60_{seed}_original_lr0.03.pth", sha)
    for model, sha in config["weights_sha256"].items():
        check_sha(HELD / "weights" / f"{model}.pth", sha)
    trained = json.loads((FUSION / "stage2_finetune.json").read_text())
    check_sha(FUSION / "protocol.json", trained["protocol_sha256"])
    protocol = json.loads((FUSION / "protocol.json").read_text())
    for item in protocol["pretraining"]["checkpoints"]:
        check_sha(RUNS / item["path"], item["sha256"])
    for model in trained["weights"]:
        check_sha(RUNS / model["path"], model["sha256"])
    ottawa = json.loads((EXTERNAL / "ottawa_verification.json").read_text())
    for file, sha in ottawa["data_and_run_sha256"].items():
        check_sha(EXTERNAL / file, sha)
    prepared = json.loads((EXTERNAL / "ottawa_prepared.json").read_text())
    check_sha(EXTERNAL / "ottawa_test.npz", prepared["sha256"])


def check_tables():
    scores = read_scores()
    with (OUT / "All_verified_scores.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        observed = scores[row["dataset"]][row["scenario"], row["group"]]
        np.testing.assert_allclose(
            [observed[metric] for metric in METRICS],
            [float(row[f"{metric}_pct"]) for metric in METRICS],
            rtol=0, atol=1e-10,
        )
    held = scores["Paderborn held-out"]
    ottawa = scores["Ottawa external"]
    return (
        len(rows),
        held["block_40", "coverage_pool"]["inner_recall"] - held["block_40", "linear"]["inner_recall"],
        ottawa["block_40", "B"]["inner_recall"] - ottawa["block_40", "A"]["inner_recall"],
    )


if __name__ == "__main__":
    check_inputs()
    count, held_gain, ottawa_gain = check_tables()
    print(f"Verified 798 archived prediction sets and {count} summary rows.")
    print(f"Original-rule inner-race recall gain: {held_gain:.2f} pp (Paderborn), {ottawa_gain:.2f} pp (Ottawa).")
