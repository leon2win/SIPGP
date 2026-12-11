"""Compare validation-locked thresholds and descriptive matched-FPR recalls."""

import csv
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


OUT = Path(__file__).resolve().parent
COHORTS = ("Paderborn", "Ottawa")
GRID = np.linspace(0, 1, 1001)
TARGET = 0.10
COLORS = {"A": "#36485A", "B": "#0072B2"}


def margins(score):
    return score[..., 2].astype(np.float64) - score[..., :2].max(axis=-1)


def roc_at_grid(score, positive, grid):
    """Maximize empirical recall subject to the FPR cap, keeping ties together."""
    order = np.argsort(-score, kind="stable")
    sorted_score, truth = score[order], positive[order]
    ends = np.r_[np.flatnonzero(sorted_score[:-1] != sorted_score[1:]), len(score) - 1]
    tp = truth.cumsum()[ends]
    fp = ends + 1 - tp
    fpr = np.r_[0, fp / (~positive).sum()]
    tpr = np.r_[0, tp / positive.sum()]
    ix = np.searchsorted(fpr, grid, side="right") - 1
    return tpr[ix], fpr[ix]


def write_rows(name, rows):
    with (OUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(archive, audit):
    curves = {(cohort, group): [] for cohort, group in itertools.product(COHORTS, "AB")}
    runs, bearings = [], []
    for entry in audit["calibration"]:
        fold, seed, group = (entry[key] for key in ("support", "seed", "group"))
        group_i = "AB".index(group)
        tag = f"{fold}_{seed}"
        cutoff = entry["threshold"]
        cal_margin = margins(archive[f"validation_{tag}_logits"])[:, :, group_i]
        cal_negative = archive[f"validation_{fold}_labels"] != 2
        np.testing.assert_allclose((cal_margin[:, cal_negative] > cutoff).mean(), entry["fpr"])
        assert entry["fpr"] <= TARGET
        for cohort in COHORTS:
            labels = archive[f"{cohort}_labels"]
            ids = archive[f"{cohort}_bearings"]
            test_scores = margins(archive[f"{cohort}_{tag}_logits"])[:, :, group_i]
            positive = labels == 2
            for mask_seed, score in zip(audit["test_masks"], test_scores):
                flagged = score > cutoff
                tpr, fpr = roc_at_grid(score, positive, GRID)
                recall10, fpr10 = roc_at_grid(score, positive, np.array([TARGET]))
                assert fpr10[0] <= TARGET
                curves[cohort, group].append(tpr)
                runs.append({
                    "cohort": cohort, "support": fold, "seed": seed, "mask": mask_seed,
                    "group": group, "threshold": cutoff,
                    "locked_recall_pct": 100 * flagged[positive].mean(),
                    "locked_fpr_pct": 100 * flagged[~positive].mean(),
                    "matched_10pct_recall_pct": 100 * recall10[0],
                    "matched_10pct_actual_fpr_pct": 100 * fpr10[0],
                })
                for name in np.unique(ids):
                    subset = ids == name
                    bearings.append({
                        "cohort": cohort, "bearing": name, "class": int(labels[subset][0]),
                        "support": fold, "seed": seed, "mask": mask_seed, "group": group,
                        "locked_inner_alarm_pct": 100 * flagged[subset].mean(),
                    })
    assert len(runs) == 120 and all(len(values) == 30 for values in curves.values())
    return runs, bearings, {key: np.mean(values, axis=0) for key, values in curves.items()}


def mean_rows(rows):
    means = {}
    for cohort in COHORTS:
        means[cohort] = {}
        for group in "AB":
            subset = [row for row in rows if row["cohort"] == cohort and row["group"] == group]
            means[cohort][group] = {
                metric: float(np.mean([r[metric] for r in subset]))
                for metric in ("locked_recall_pct", "locked_fpr_pct", "matched_10pct_recall_pct",
                               "matched_10pct_actual_fpr_pct")
            }
        means[cohort]["B-A"] = {
            metric: means[cohort]["B"][metric] - means[cohort]["A"][metric]
            for metric in means[cohort]["A"]
        }
    return means


def draw(means, curves):
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.75,
        "legend.frameon": False,
    })
    figure, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.16, 3.22))
    figure.subplots_adjust(left=0.11, right=0.98, bottom=0.22, top=0.77, wspace=0.26)
    max_locked_fpr = max(means[c][g]["locked_fpr_pct"] for c, g in itertools.product(COHORTS, "AB"))
    x_max = min(100, max(30, int(np.ceil((max_locked_fpr + 3) / 10) * 10)))
    max_tpr = max(100 * curves[key][int(x_max * 10)] for key in curves)
    max_locked_recall = max(means[c][g]["locked_recall_pct"] for c, g in itertools.product(COHORTS, "AB"))
    y_max = min(100, max(40, int(np.ceil((max(max_tpr, max_locked_recall) + 3) / 10) * 10)))
    for ax, cohort, title in zip(axes, COHORTS, ("(a) Paderborn held-out", "(b) Ottawa external")):
        ax.axvline(10, color="#92979E", linestyle=":", linewidth=1.1, zorder=1)
        ax.plot([0, min(x_max, y_max)], [0, min(x_max, y_max)],
                color="#D1D5D9", linewidth=0.8, zorder=0)
        for group, line, marker in (("A", "--", "o"), ("B", "-", "s")):
            color = COLORS[group]
            ax.step(100 * GRID, 100 * curves[cohort, group], where="post",
                    color=color, linestyle=line, linewidth=1.5, zorder=2)
            result = means[cohort][group]
            ax.plot(result["locked_fpr_pct"], result["locked_recall_pct"], marker=marker,
                    color=color, markerfacecolor="white", markeredgewidth=1.3,
                    markersize=5.5, linestyle="none", zorder=4)
            ax.plot(10, result["matched_10pct_recall_pct"], marker=marker,
                    color=color, markersize=4, linestyle="none", zorder=3)
        ax.set(xlim=(0, x_max), ylim=(0, y_max))
        ax.set_title(title, loc="left", fontsize=10, pad=7)
        ax.set_xticks(np.arange(0, x_max + 1, 10))
        ax.set_yticks(np.arange(0, y_max + 1, 10))
        ax.grid(axis="y", color="#E3E6EA", linewidth=0.55)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Inner-race recall (%)")
    figure.supxlabel("Inner-race false-alarm rate (%)", x=0.545, y=0.105, fontsize=9)
    handles = [
        Line2D([], [], color=COLORS["A"], linestyle="--", label="A  CoWS"),
        Line2D([], [], color=COLORS["B"], label="B  CoWS + GP"),
        Line2D([], [], color="#454A50", marker="o", linestyle="none", markersize=5,
               markerfacecolor="white", label="Validation-locked"),
        Line2D([], [], color="#454A50", marker="o", linestyle="none", markersize=4,
               label="Matched on test at 10%"),
    ]
    figure.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.515, 0.98),
                  columnspacing=1.15, handletextpad=0.45, handlelength=1.75)
    figure.savefig(OUT / "GP_40pct_inner_race_roc.pdf")
    figure.savefig(OUT / "GP_40pct_inner_race_roc.png", dpi=600)
    plt.close(figure)


def main():
    audit = json.loads((OUT / "replay_and_thresholds.json").read_text())
    assert audit["target_fpr"] == TARGET
    assert len(audit["replay"]) == 120
    with np.load(OUT / "frozen_logits_40pct.npz") as archive:
        runs, bearings, curves = evaluate(archive, audit)
    means = mean_rows(runs)
    write_rows("paired_operating_points.csv", runs)
    write_rows("per_bearing_operating_points.csv", bearings)
    write_rows("roc_grid.csv", [
        {"cohort": cohort, "group": group, "target_fpr_pct": 100*fpr, "mean_recall_pct": 100*tpr}
        for (cohort, group), curve in curves.items() for fpr, tpr in zip(GRID, curve)
    ])
    (OUT / "operating_point_summary.json").write_text(json.dumps(means, indent=2) + "\n")
    draw(means, curves)
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    main()
