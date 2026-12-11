"""Audit archived A/B predictions at 40% contiguous loss and plot paired confusion."""

import csv
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np


OUT = Path(__file__).resolve().parent
RUNS = OUT.parents[1] / "batch_study"
HELD = RUNS / "results_missing_final"
OTTAWA = RUNS / "results_attention_pool_fusion" / "revalidation"
SCENARIO = "block_40"
CLASSES = ("Healthy", "Outer race", "Inner race")
METRICS = ("accuracy", "macro_f1", "inner_recall", "inner_false_alarm")
STEM = "GP_40pct_paired_confusion"


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_hashes(folder, expected):
    for filename, checksum in expected.items():
        assert digest(folder / filename) == checksum, filename


def summarize(cohort, folder, prefix, methods, fields, n_bearings, windows_per_bearing):
    with np.load(folder / f"{prefix}test.npz") as test:
        labels, bearings = test["labels"], test["bearings"]
    names, counts = np.unique(bearings, return_counts=True)
    assert len(names) == n_bearings and np.all(counts == windows_per_bearing)
    for name in names:
        assert len(np.unique(labels[bearings == name])) == 1
    np.testing.assert_array_equal(np.bincount(labels), [len(labels) // 3] * 3)
    row_names = dict(zip(methods, "AB"))
    rows = read_json(folder / f"{prefix}results.json")
    reference = OUT.parents[1] / "manuscript_display" / "All_verified_scores.csv"
    with reference.open(newline="") as file:
        score_reference = {
            row["group"]: row for row in csv.DictReader(file)
            if row["dataset"] == cohort and row["scenario"] == SCENARIO
        }

    matrices = {g: [] for g in "AB"}
    scores = {g: [] for g in "AB"}
    pairs = {}
    masks_seeds = range(120201, 120206)
    with np.load(folder / f"{prefix}masks.npz") as masks:
        for seed in masks_seeds:
            mask = masks[f"{SCENARIO}_{seed}"]
            assert mask.dtype == np.bool_ and mask.shape == (len(labels), 1024)
            np.testing.assert_array_equal(mask.sum(axis=1), 410)
            starts = mask & ~np.pad(mask[:, :-1], ((0, 0), (1, 0)))
            np.testing.assert_array_equal(starts.sum(axis=1), 1)

    with np.load(folder / f"{prefix}predictions.npz") as predictions:
        for row in rows:
            method = row[fields[-1]]
            if row["scenario"] != SCENARIO or method not in row_names:
                continue
            key = "_".join(str(row[field]) for field in fields)
            pred = predictions[key]
            assert pred.shape == labels.shape and np.isin(pred, [0, 1, 2]).all()
            pair_id = (row[fields[0]], row["model_seed"], row["mask_seed"])
            group = row_names[method]
            pair = pairs.setdefault(pair_id, {})
            assert group not in pair, (pair_id, group)
            pair[group] = pred
            cm = np.bincount(3 * labels + pred, minlength=9).reshape(3, 3)
            np.testing.assert_array_equal(cm, row["confusion"])
            support = cm.sum(axis=1)
            tp = cm.diagonal()
            np.testing.assert_allclose(tp / support, row["recall"], atol=1e-12, rtol=0)
            for name in names:
                subset = bearings == name
                if "per_bearing" in row:
                    entry = row["per_bearing"][name]
                    assert entry["support"] == subset.sum()
                    assert entry["correct"] == (pred[subset] == labels[subset]).sum()
                else:
                    entry = row["bearings"][name]
                    assert entry["label"] == labels[subset][0]
                    assert entry["n"] == subset.sum()
                    np.testing.assert_array_equal(
                        np.bincount(pred[subset], minlength=3), entry["predicted_counts"]
                    )
            metrics = {
                "accuracy": tp.sum() / cm.sum(),
                "macro_f1": np.mean(2 * tp / (support + cm.sum(axis=0))),
                "inner_recall": tp[2] / support[2],
                "inner_false_alarm": cm[:2, 2].sum() / support[:2].sum(),
            }
            for metric, value in metrics.items():
                if metric in row:
                    np.testing.assert_allclose(value, row[metric], atol=1e-12, rtol=0)
            scores[group].append([metrics[m] for m in METRICS])
            matrices[group].append(100 * cm / support[:, None])

    assert set(pairs) == set(itertools.product((0, 1), (1, 2, 3), masks_seeds))
    assert all(set(pair) == {"A", "B"} for pair in pairs.values())
    average = {group: np.mean(value, axis=0) for group, value in matrices.items()}
    average["B-A"] = average["B"] - average["A"]
    np.testing.assert_allclose(average["A"].sum(axis=1), 100)
    np.testing.assert_allclose(average["B"].sum(axis=1), 100)
    np.testing.assert_allclose(average["B-A"].sum(axis=1), 0, atol=1e-12)

    group_scores = {}
    for method, group in row_names.items():
        actual = 100 * np.mean(scores[group], axis=0)
        expected = [float(score_reference[method][f"{metric}_pct"]) for metric in METRICS]
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
        group_scores[group] = dict(zip(METRICS, actual))

    transitions = {}
    for cls, class_name in enumerate(CLASSES[:2]):
        in_class = labels == cls
        into = sum(np.count_nonzero((p["A"][in_class] != 2) & (p["B"][in_class] == 2))
                   for p in pairs.values())
        out_of = sum(np.count_nonzero((p["A"][in_class] == 2) & (p["B"][in_class] != 2))
                     for p in pairs.values())
        net = into - out_of
        np.testing.assert_allclose(
            100 * net / (len(pairs) * in_class.sum()), average["B-A"][cls, 2], atol=1e-12
        )
        transitions[class_name] = {
            "into_inner": into, "out_of_inner": out_of, "net": net,
            "delta_within_class_pp": average["B-A"][cls, 2],
            "contribution_to_overall_false_alarm_delta_pp":
                100 * net / (len(pairs) * (labels != 2).sum()),
        }
    net_total = sum(t["net"] for t in transitions.values())
    np.testing.assert_allclose(
        sum(t["contribution_to_overall_false_alarm_delta_pp"] for t in transitions.values()),
        group_scores["B"]["inner_false_alarm"] - group_scores["A"]["inner_false_alarm"],
        atol=1e-12,
    )
    for entry in transitions.values():
        entry["net_share_pct"] = 100 * entry["net"] / net_total
    return average, {
        "physical_bearings": n_bearings, "windows": len(labels), "pairs": len(pairs),
        "mean_scores_pct": group_scores, "inner_false_alarm_transitions": transitions,
    }


def relative_luminance(rgb):
    srgb = np.array(rgb[:3])
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return linear @ [0.2126, 0.7152, 0.0722]


def draw(results, audit):
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42,
        "axes.linewidth": 0.55, "axes.labelcolor": "#252b32", "text.color": "#1f252c",
    })
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 5.15))
    fig.subplots_adjust(left=0.166, right=0.972, top=0.844, bottom=0.197, wspace=0.19, hspace=0.34)
    fig.text(0.96, 0.918, "40% contiguous gap", ha="right")
    styles = ((plt.get_cmap("Blues"), Normalize(0, 100)),) * 2 + (
        (plt.get_cmap("RdBu_r"), TwoSlopeNorm(vmin=-16, vcenter=0, vmax=16)),
    )
    handles = []
    for row, (cohort, matrices) in enumerate(results.items()):
        count = audit[cohort]["physical_bearings"]
        fig.text(0.166, (0.918, 0.528)[row], f"{cohort}  |  {count} physical bearings",
                 weight="bold", size=10)
        for col, group in enumerate(("A", "B", "B-A")):
            ax = axes[row, col]
            values = matrices[group]
            cmap, norm = styles[col]
            assert np.all((values >= norm.vmin) & (values <= norm.vmax))
            image = ax.imshow(values, cmap=cmap, norm=norm, interpolation="none")
            if row == 0:
                handles.append(image)
            title = ("A  CoWS", "B  CoWS + GP", "B − A")[col]
            panel = chr(ord("a") + row * 3 + col)
            ax.set_title(f"({panel})  {title}", loc="left", fontsize=9.5, pad=5)
            bottom_labels = ("Healthy", "Outer\nrace", "Inner\nrace")
            ax.set_xticks(range(3), bottom_labels if row == 1 else [""] * 3, linespacing=1.4)
            ax.set_yticks(range(3), CLASSES if col == 0 else [""] * 3)
            ax.tick_params(axis="both", length=0, pad=4)
            ax.set_xticks([0.5, 1.5], minor=True)
            ax.set_yticks([0.5, 1.5], minor=True)
            ax.grid(which="minor", color="white", linewidth=0.9)
            ax.tick_params(which="minor", bottom=False, left=False)
            for i, j in itertools.product(range(3), repeat=2):
                v = values[i, j]
                cell = f"{v:+.2f}" if col == 2 else f"{v:.2f}"
                lum = relative_luminance(cmap(norm(v)))
                color = "black" if lum >= 0.179 else "white"
                ax.text(j, i, cell, ha="center", va="center", color=color,
                        weight="bold" if col == 2 and j == 2 else "normal")
    fig.text(0.032, 0.56, "True class", rotation=90, ha="center", va="center")
    fig.text(0.568, 0.115, "Predicted class", ha="center", va="center")
    for col, x, width, ticks, label in (
        (0, 0.235, 0.37, [0, 25, 50, 75, 100], "Row-normalized (%)"),
        (2, 0.723, 0.21, [-16, -8, 0, 8, 16], "Change (percentage points)"),
    ):
        cax = fig.add_axes([x, 0.075, width, 0.014])
        bar = fig.colorbar(handles[col], cax=cax, orientation="horizontal", ticks=ticks)
        bar.ax.tick_params(length=2, pad=1)
        bar.set_label(label, labelpad=2)
    fig.savefig(OUT / f"{STEM}.pdf")
    fig.savefig(OUT / f"{STEM}.png", dpi=600)
    plt.close(fig)


def main():
    held_cfg = read_json(HELD / "config.json")
    verify_hashes(HELD, {name: held_cfg[key] for name, key in (
        ("test.npz", "test_sha256"), ("masks.npz", "masks_sha256"),
        ("manifest.json", "manifest_sha256"), ("protocol.json", "protocol_sha256"),
    )})
    verify_hashes(OTTAWA, read_json(OTTAWA / "ottawa_verification.json")["data_and_run_sha256"])
    verify_hashes(OTTAWA, {"ottawa_test.npz": read_json(OTTAWA / "ottawa_prepared.json")["sha256"]})

    results, audit = {}, {}
    configs = (
        ("Paderborn held-out", HELD, "", ("linear", "coverage_pool"),
         ("support_set", "model_seed", "scenario", "mask_seed", "method"), 6, 300),
        ("Ottawa external", OTTAWA, "ottawa_", ("A", "B"),
         ("support", "panel", "model_seed", "scenario", "mask_seed", "group"), 15, 100),
    )
    for cohort, *config in configs:
        results[cohort], audit[cohort] = summarize(cohort, *config)
    draw(results, audit)
    with (OUT / f"{STEM}.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["cohort", "group", "true_class", "predicted_class", "value", "unit"])
        for cohort, matrices in results.items():
            for group, values in matrices.items():
                for i, j in itertools.product(range(3), repeat=2):
                    writer.writerow([cohort, group, CLASSES[i], CLASSES[j], f"{values[i, j]:.10f}",
                                     "percentage points" if group == "B-A" else "percent"])
    (OUT / f"{STEM}_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
