"""Paired, retrospective 40% single-gap controls on two fixed cohorts."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
STEP2 = OUT.parent / "step_02_matched_false_alarm"
sys.path.insert(0, str(STEP2))
from export_scores import FUSION, HELD, STEM, ResNet1D, checked, margins, read_json, test_inputs
from evaluate_roc import roc_at_grid

SHIFTS = (0, -8, 8, 16)


@torch.inference_mode()
def predict(model, x, missing, device):
    chunks = []
    for start in range(0, len(x), 256):
        sl = slice(start, start + 256)
        features = torch.from_numpy(x[sl, None]).to(device)
        observed = torch.from_numpy((~missing[sl, None]).astype(np.float32)).to(device)
        for layer in STEM:
            features = getattr(model, layer)(features)
        assert features.shape[-1] == 32
        bins = F.adaptive_avg_pool1d(observed, 32)
        weights = F.avg_pool1d(bins, 5, stride=1, padding=2, count_include_pad=False)
        scores = []
        for shift in SHIFTS:
            w = weights.roll(shift, dims=-1)
            pooled = (features * w).sum(-1) / w.sum(-1).clamp_min(1e-8)
            scores.append(model.fc(pooled))
        chunks.append(torch.stack(scores, dim=1).cpu().numpy())
    return np.concatenate(chunks)


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    torch.set_num_threads(4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    data = test_inputs()
    protocol = read_json(FUSION / "protocol.json")
    archive = np.load(STEP2 / "frozen_logits_40pct.npz")
    runs, bearings = [], []
    for support in protocol["shared"]["supports"]:
        fold = support["support"]
        for seed in protocol["pretraining"]["seeds"]:
            tag = f"{fold}_{seed}"
            weights = checked(HELD / "weights" / f"{tag}.pth",
                              support["existing_original_finetuned_weights_sha256"][str(seed)])
            model = ResNet1D.resnet50_1D(num_classes=3)
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            model.eval().to(device)
            for cohort, (cases, truth, ids) in data.items():
                saved = archive[f"{cohort}_{tag}_logits"]
                np.testing.assert_array_equal(truth, archive[f"{cohort}_labels"])
                np.testing.assert_array_equal(ids, archive[f"{cohort}_bearings"])
                pos = truth == 2
                for idx, (mask_seed, x, mask) in enumerate(cases):
                    a, b = saved[idx,:,0], saved[idx,:,1]
                    scores = predict(model, x, mask, device)
                    assert np.isfinite(scores).all()
                    np.testing.assert_array_equal(scores[:,0], b)
                    cap = ((b.argmax(1) == 2)[~pos]).mean()
                    keys = dict(cohort=cohort, support=fold, seed=seed, mask=mask_seed)
                    for bearing in np.unique(ids[pos]):
                        sub = ids == bearing
                        gain = (b[sub].argmax(1)==2).mean() - (a[sub].argmax(1)==2).mean()
                        bearings.append(dict(**keys, bearing=str(bearing), delta_pp=100*gain))
                    for method, logits in [('ordinary', a)] + [(str(s), scores[:,j]) for j,s in enumerate(SHIFTS)]:
                        pred = logits.argmax(1)
                        matched, actual = roc_at_grid(margins(logits), pos, np.array([cap]))
                        assert actual[0] <= cap
                        cm = np.bincount(3*truth+pred, minlength=9).reshape(3,3)
                        f1 = (2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
                        runs.append(dict(**keys, method=method, accuracy=100*(pred==truth).mean(),
                                         macro_f1=100*f1, recall=100*(pred[pos]==2).mean(),
                                         fpr=100*(pred[~pos]==2).mean(), budget=100*cap,
                                         matched_recall=100*matched[0], actual_fpr=100*actual[0]))
            print("Verified", tag, flush=True)
    archive.close()
    assert len(runs)==300
    summary, leave_one = [], []
    for cohort in data:
        for method in ('ordinary', *(str(s) for s in SHIFTS)):
            group = [r for r in runs if r['cohort']==cohort and r['method']==method]
            assert len(group)==30
            summary.append(dict(cohort=cohort, method=method, pairs=len(group),
                                **{k:np.mean([r[k] for r in group]) for k in list(group[0])[5:]}))
        subset=[r for r in bearings if r['cohort']==cohort]
        means={}
        for bearing in sorted({r['bearing'] for r in subset}):
            values=[r['delta_pp'] for r in subset if r['bearing']==bearing]
            assert len(values)==30
            means[bearing]=np.mean(values)
        for bearing,gain in means.items():
            leave_one.append(dict(cohort=cohort, omitted=bearing, own_gain_pp=gain,
                                  remaining_mean_pp=np.mean([v for k,v in means.items() if k!=bearing])))
    write("paired_controls.csv",runs)
    write("summary.csv",summary)
    write("leave_one_bearing.csv",leave_one)
    print(json.dumps(dict(device=device, pairs=60, shifts=SHIFTS)))


if __name__ == "__main__":
    main()
