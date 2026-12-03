"""Replay the SIPGP development experiment and evaluate the locked Ottawa cohort."""
import argparse
from itertools import product
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from attention_pool_fusion_stage2 import GROUPS, METRICS, OUT, collect, panel, read
from cross_bearing_evaluate import ROOT, ResNet1D, load_split
from missing_final_validation import digest, make_cases, write_json
from missing_pool_pilot import STEM, gated_pool, interpolate, masked_input
from missing_spectrum_pilot import covariance_band_energy

RESULTS = OUT / 'revalidation'
EXPONENTS = {'D_soft': 0.5, 'D_strong': 2.0}
STAGE2_KEY = ('support', 'panel', 'model_seed', 'scenario', 'mask_seed', 'group')
HISTORICAL_GP_KEY = ('support_set', 'model_seed', 'scenario', 'mask_seed', 'method')


def key(row, fields=STAGE2_KEY):
    return '_'.join(str(row[name]) for name in fields)


def check_file(path, expected_sha):
    assert digest(path) == expected_sha, path


def weight_pairs(protocol, device):
    original_dir = ROOT / 'results_missing_final' / 'weights'
    trained = read(OUT / 'stage2_finetune.json')
    check_file(OUT / 'protocol.json', trained['protocol_sha256'])
    lookup = {(row['support'], row['seed']): row for row in trained['weights']}
    for support in protocol['shared']['supports']:
        fold = support['support']
        for name, sha in support['input_sha256'].items():
            check_file(ROOT / 'cross_bearing_data' / str(fold) / name, sha)
        for seed in protocol['pretraining']['seeds']:
            masked = lookup[fold, seed]
            original = original_dir / f'{fold}_{seed}.pth'
            check_file(original, support['existing_original_finetuned_weights_sha256'][str(seed)])
            check_file(ROOT / masked['path'], masked['sha256'])
            for name, cp in (('AB', original), ('CD', ROOT / masked['path'])):
                model = ResNet1D.resnet50_1D(num_classes=3)
                model.load_state_dict(torch.load(cp, map_location='cpu', weights_only=True))
                yield fold, seed, name, model.eval().to(device)


@torch.inference_mode()
def predict(model, waves, missing, groups, device):
    ordinary, weighted, *variants = groups
    predictions = {group: [] for group in groups}
    for start in range(0, len(waves), 256):
        chunk = slice(start, start + 256)
        features = torch.from_numpy(waves[chunk, None, :]).to(device)
        observed = torch.from_numpy((~missing[chunk, None, :]).astype(np.float32)).to(device)
        for layer in STEM:
            features = getattr(model, layer)(features)
        encodings = {ordinary: model.avgpool(features).flatten(1),
                     weighted: gated_pool(features, observed)}
        if variants:
            coverage = F.adaptive_avg_pool1d(observed, features.shape[-1])
            coverage = F.avg_pool1d(coverage, 5, stride=1, padding=2, count_include_pad=False)
            for group in variants:
                weights = coverage.pow(EXPONENTS[group])
                encodings[group] = (features * weights).sum(-1) / weights.sum(-1).clamp_min(1e-8)
        for group, encoded in encodings.items():
            predictions[group].append(model.fc(encoded).argmax(1).cpu().numpy())
    predictions = {group: np.concatenate(chunks) for group, chunks in predictions.items()}
    if not missing.any():
        assert all(np.array_equal(predictions[ordinary], values) for values in predictions.values())
    return predictions


def summarize(rows):
    summary = {}
    for scenario in dict.fromkeys(r['scenario'] for r in rows):
        scenario_rows = [r for r in rows if r['scenario'] == scenario]
        grouped = {g: [r for r in scenario_rows if r['group'] == g]
                   for g in dict.fromkeys(r['group'] for r in scenario_rows)}
        means = {g: {m: 100 * mean(r[m] for r in group) for m in METRICS} for g, group in grouped.items()}
        support = {fold: {g: {m: 100 * mean(r[m] for r in group if r['support'] == fold) for m in METRICS}
                          for g, group in grouped.items()} for fold in (0, 1)}
        per_bearing = {b: {g: 100 * mean(r['bearings'][b]['recall'] for r in group if b in r['bearings'])
                           for g, group in grouped.items()}
                       for b in sorted({b for r in scenario_rows for b in r['bearings']})}
        summary[scenario] = {'means_pct': means, 'support_means_pct': support,
                             'per_bearing_recall_pct': per_bearing,
                             'score_rows_per_group': {g: len(group) for g, group in grouped.items()}}
    return summary


def baseline_audit():
    source = ROOT / 'results_missing_final'
    cfg = read(source / 'config.json')
    for name, suffix in (('test', 'npz'), ('manifest', 'json'), ('masks', 'npz'), ('protocol', 'json')):
        check_file(source / f'{name}.{suffix}', cfg[f'{name}_sha256'])
    with np.load(source / 'test.npz') as data, np.load(source / 'predictions.npz') as predictions:
        rows = read(source / 'results.json')
        assert len(rows) == len(predictions.files) == 224
        for row in rows:
            recalculated = collect(data['labels'], data['bearings'], predictions[key(row, HISTORICAL_GP_KEY)])
            for metric in ('accuracy', 'macro_f1', 'recall', 'confusion'):
                assert np.allclose(recalculated[metric], row[metric], rtol=0, atol=1e-12)
            for name, counts in row['per_bearing'].items():
                bearing = recalculated['bearings'][name]
                assert counts['support'] == bearing['n']
                assert counts['correct'] == bearing['predicted_counts'][bearing['label']]
    return len(rows)


def development(device):
    plan = read(RESULTS / 'plan.json')
    assert plan['candidate_exponents'] == EXPONENTS
    protocol = read(OUT / 'protocol.json')
    audited_gp_rows = baseline_audit()
    extra = ROOT / 'fusion_new_data'
    for filename, sha in protocol['development']['common_panel_sha256'].items():
        check_file(extra / filename, sha)
    common = panel(extra, 'extra', 0)
    panels = {}
    for support in protocol['shared']['supports']:
        fold = support['support']
        check_file(ROOT / 'results_missing_stage1' / f'fold_{fold}_masks.npz', support['reciprocal_masks_sha256'])
        panels[fold] = {'reciprocal': panel(ROOT / 'cross_bearing_data' / str(fold), 'reciprocal', fold),
                        'extra': common}
    legacy = {key(r): r for r in read(OUT / 'stage2_results.json')}
    rows = []
    replay_differences = []
    with np.load(OUT / 'stage2_predictions.npz') as previous:
        assert set(previous.files) == set(legacy)
        for fold, seed, pair, model in weight_pairs(protocol, device):
            groups = GROUPS[pair] + (tuple(EXPONENTS) if pair == 'CD' else ())
            for name, (ids, labels, variants) in panels[fold].items():
                for scenario, mask_seed, mask, waves in variants:
                    for group, pred in predict(model, waves, mask, groups, device).items():
                        row = collect(labels, ids, pred, support=fold, panel=name, model_seed=seed, scenario=scenario,
                                      mask_seed=mask_seed, group=group)
                        identifier = key(row)
                        if identifier in legacy:
                            old = legacy.pop(identifier)
                            saved = collect(labels, ids, previous[identifier])
                            assert all(saved[m] == old[m] for m in (*METRICS, 'confusion', 'bearings')), identifier
                            count = int(np.count_nonzero(previous[identifier] != pred))
                            if count:
                                replay_differences.append({'key': identifier, 'different_predictions': count})
                        rows.append(row)
            print(f'Development replay: support {fold}, seed {seed}, {pair}, {len(rows)} rows', flush=True)
    assert not legacy and len(rows) == 432
    summary = summarize(rows)
    main = summary['block_40']
    means, supports = main['means_pct'], main['support_means_pct']
    eps = 1e-10
    eligible = [group for group in EXPONENTS
                if means[group]['accuracy'] > means['D']['accuracy'] + eps
                and means[group]['inner_false_alarm'] <= means['D']['inner_false_alarm'] + eps
                and all(s[group]['accuracy'] >= s['D']['accuracy'] - eps for s in supports.values())]
    choice = max(eligible, key=lambda g: (means[g]['accuracy'], means[g]['macro_f1'])) if eligible else 'D'
    selection = {'group': choice, 'coverage_exponent': EXPONENTS.get(choice, 1.0),
                 'eligible_candidates': eligible, 'stage2_rows_recalculated': 288,
                 'stage2_rows_with_inference_changes': replay_differences, 'historical_gp_rows_recalculated': audited_gp_rows,
                 'plan_sha256': digest(RESULTS / 'plan.json')}
    assert not replay_differences, replay_differences
    write_json(RESULTS / 'development_results.json', rows)
    write_json(RESULTS / 'development_summary.json', summary)
    write_json(RESULTS / 'locked_candidate.json', selection)
    print('Locked candidate:', selection, flush=True)


def external(device):
    protocol = read(OUT / 'protocol.json')
    selection = read(RESULTS / 'locked_candidate.json')
    check_file(RESULTS / 'plan.json', selection['plan_sha256'])
    prepared = read(RESULTS / 'ottawa_prepared.json')
    check_file(RESULTS / 'ottawa_test.npz', prepared['sha256'])
    with np.load(RESULTS / 'ottawa_test.npz') as data:
        waves, labels, ids = (data[k] for k in ('waves', 'labels', 'bearings'))
    raw_manifest = read(OUT / 'ottawa_holdout_manifest.json')
    assert {r['filename']: r['raw_sha256'] for r in prepared['records']} == {
        r['filename']: r['sha256'] for r in raw_manifest}
    assert np.array_equal(np.unique(ids), sorted(f'UO{r["bearing_id"]:02d}' for r in raw_manifest))
    assert np.bincount(labels).tolist() == [500, 500, 500]
    assert all((labels[ids == f'UO{r["bearing_id"]:02d}'] == r['label']).all() for r in raw_manifest)
    variants = []
    masks = {}
    for scenario, mask_seed, mask in make_cases(waves):
        if scenario not in protocol['confirmation']['scenarios']:
            continue
        observed = masked_input(waves, mask)
        variants.append((scenario, mask_seed, mask, interpolate(observed, mask),
                         covariance_band_energy(observed, mask)))
        masks[f'{scenario}_{mask_seed}'] = mask
    assert len(variants) == 11
    np.savez_compressed(RESULTS / 'ottawa_masks.npz', **masks)
    rows, predictions = [], {}

    def save(guessed, **settings):
        row = collect(labels, ids, guessed, panel='ottawa', **settings)
        rows.append(row)
        predictions[key(row)] = guessed

    for fold in (0, 1):
        train_values, train_labels = load_split(fold, 'train').tensors
        train = train_values[:, 0].numpy()
        bands = covariance_band_energy(train, np.zeros_like(train, dtype=bool))
        centers = np.stack([bands[train_labels.numpy() == k].mean(0) for k in range(3)])
        for scenario, mask_seed, _, _, features in variants:
            guessed = abs(features[:, None] - centers).sum(2).argmin(1)
            save(guessed, support=fold, model_seed=None, scenario=scenario, mask_seed=mask_seed, group='spectrum')

    choice = selection['group']
    for fold, seed, pair, model in weight_pairs(protocol, device):
        groups = GROUPS[pair] + ((choice,) if pair == 'CD' and choice != 'D' else ())
        for scenario, mask_seed, mask, values, _ in variants:
            for group, guessed in predict(model, values, mask, groups, device).items():
                save(guessed, support=fold, model_seed=seed, scenario=scenario, mask_seed=mask_seed, group=group)
        print(f'Ottawa: support {fold}, seed {seed}, {pair}, {len(rows)} rows', flush=True)
    expected = (24 + 2 + (6 if choice != 'D' else 0)) * 11
    assert len(rows) == len(predictions) == expected
    write_json(RESULTS / 'ottawa_results.json', rows)
    write_json(RESULTS / 'ottawa_summary.json', summarize(rows))
    np.savez_compressed(RESULTS / 'ottawa_predictions.npz', **predictions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('development', 'external'))
    step = parser.parse_args().step
    torch.set_num_threads(4)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    (development if step == 'development' else external)(device)
