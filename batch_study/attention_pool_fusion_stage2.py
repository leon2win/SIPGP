"""Evaluate four paired attention/pooling variants on the locked development panels."""
import json
from statistics import mean

import numpy as np
import torch

from cross_bearing_evaluate import ROOT, ResNet1D
from missing_final_validation import digest, write_json
from missing_pool_pilot import cases, confusion, metrics, predict

OUT = ROOT / 'results_attention_pool_fusion'
GROUPS = {'AB': ('A', 'B'), 'CD': ('C', 'D')}
METRICS = ('macro_f1', 'accuracy', 'inner_recall', 'healthy_to_inner', 'outer_to_inner', 'inner_false_alarm')


def read(path):
    return json.loads(path.read_text())


def panel(folder, split, fold):
    records = read(folder / 'manifest.json')
    if split == 'reciprocal':
        records = [record for record in records if record['split'] == 'test']
    with np.load(folder / 'test.npz') as data:
        x, y = data['waves'], data['labels']
    ids = np.repeat([r['bearing'] for r in records], [r['windows'] for r in records])
    expected_y = np.repeat([r['label'] for r in records], [r['windows'] for r in records])
    assert len(ids) == len(x) and np.array_equal(y, expected_y)
    variants = []
    for rate, mode, seed, mask, _, interpolated in cases(x, split, fold):
        if mode == 'clean' or (mode == 'contiguous_block' and rate == 40):
            scenario = 'clean' if mode == 'clean' else 'block_40'
            assert np.all(mask.sum(axis=1) == (0 if rate == 0 else 410))
            runs = mask & ~np.column_stack((np.zeros(len(mask), dtype=bool), mask[:, :-1]))
            assert (runs.sum(axis=1) == (rate > 0)).all()
            variants.append((scenario, seed, mask, interpolated))
    assert len(variants) == 6
    return ids, y, variants


def collect(y, ids, predicted, **settings):
    cm = confusion(y, predicted)
    support = cm.sum(axis=1)
    result = {**settings, **metrics(cm), 'inner_recall': float(cm[2, 2] / support[2]),
              'healthy_to_inner': float(cm[0, 2] / support[0]), 'outer_to_inner': float(cm[1, 2] / support[1]),
              'inner_false_alarm': float(cm[:2, 2].sum() / support[:2].sum()), 'bearings': {}}
    for name in np.unique(ids):
        subset = ids == name
        b_labels = np.unique(y[subset])
        assert len(b_labels) == 1
        scores = np.bincount(predicted[subset], minlength=3)
        result['bearings'][name] = {'label': int(b_labels[0]), 'n': int(subset.sum()),
                                    'predicted_counts': scores.tolist(),
                                    'recall': float(scores[b_labels[0]] / subset.sum())}
    assert sum(b['n'] for b in result['bearings'].values()) == len(y)
    return result


def summarize(rows):
    summary = {}
    for scenario in ('clean', 'block_40'):
        matching = [r for r in rows if r['scenario'] == scenario]
        expected = 12 if scenario == 'clean' else 60
        by_group = {group: [r for r in matching if r['group'] == group] for group in 'ABCD'}
        assert all(len(subset) == expected for subset in by_group.values())
        averages = {g: {m: 100 * mean(r[m] for r in subset) for m in METRICS}
                    for g, subset in by_group.items()}
        bearings = {}
        for name in sorted({name for r in matching for name in r['bearings']}):
            bearings[name] = {g: 100 * mean(r['bearings'][name]['recall'] for r in subset if name in r['bearings'])
                              for g, subset in by_group.items()}
        supports = {}
        for support in (0, 1):
            supports[support] = {g: {m: 100 * mean(r[m] for r in subset if r['support'] == support)
                                     for m in METRICS} for g, subset in by_group.items()}
        pairs = {}
        for row in matching:
            key = (row['support'], row['panel'], row['model_seed'], row['mask_seed'])
            result = pairs.setdefault(key, {})
            assert row['group'] not in result
            result[row['group']] = row
        assert len(pairs) == expected and all(set(p) == set('ABCD') for p in pairs.values())
        effects = {
            'D_minus_B': {m: averages['D'][m] - averages['B'][m] for m in METRICS},
            'D_minus_C': {m: averages['D'][m] - averages['C'][m] for m in METRICS},
            'interaction': {m: (averages['D'][m] - averages['C'][m]) -
                            (averages['B'][m] - averages['A'][m]) for m in METRICS}
        }
        paired_counts = {}
        for metric in METRICS:
            delta = np.array([p['D'][metric] - p['B'][metric] for p in pairs.values()])
            paired_counts[metric] = {'higher': int((delta > 1e-12).sum()),
                                     'equal': int((abs(delta) <= 1e-12).sum()),
                                     'lower': int((delta < -1e-12).sum())}
        summary[scenario] = {'means_pct': averages, 'support_means_pct': supports,
                             'per_bearing_recall_pct': bearings, 'effect_pp': effects,
                             'paired_D_vs_B_counts': paired_counts}
    return summary


def main():
    torch.set_num_threads(4)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    protocol = read(OUT / 'protocol.json')
    trained = read(OUT / 'stage2_finetune.json')
    assert trained['protocol_sha256'] == digest(OUT / 'protocol.json')
    assert trained['device'] == str(device)
    masked_weights = {(w['support'], w['seed']): w for w in trained['weights']}
    assert len(masked_weights) == 6
    prior = read(ROOT / 'results_missing_pool_pilot' / 'augmented_40pct.json')['results']
    prior_confusion = {(r['fold'], r['split'], r['model_seed'], r['rate'], r['mask_seed'], r['method']):
                       r['confusion'] for r in prior}

    extra_folder = ROOT / 'fusion_new_data'
    for name, sha in protocol['development']['common_panel_sha256'].items():
        assert digest(extra_folder / name) == sha
    extra_panel = panel(extra_folder, 'extra', 0)
    rows, predictions = [], {}
    for settings in protocol['shared']['supports']:
        fold = settings['support']
        support_folder = ROOT / 'cross_bearing_data' / str(fold)
        for name, sha in settings['input_sha256'].items():
            assert digest(support_folder / name) == sha
        mask_file = ROOT / 'results_missing_stage1' / f'fold_{fold}_masks.npz'
        assert digest(mask_file) == settings['reciprocal_masks_sha256']
        panels = {'reciprocal': panel(support_folder, 'reciprocal', fold), 'extra': extra_panel}
        for ids, _, _ in panels.values():
            assert set(ids).isdisjoint(settings['bearing_split']['train'])
        for seed in protocol['pretraining']['seeds']:
            file = f'{fold}_{seed}.pth'
            original = ROOT / 'results_missing_final' / 'weights' / file
            assert digest(original) == settings['existing_original_finetuned_weights_sha256'][str(seed)]
            masked = masked_weights[fold, seed]
            assert digest(ROOT / masked['path']) == masked['sha256']
            for pair, path in (('AB', original), ('CD', ROOT / masked['path'])):
                model = ResNet1D.resnet50_1D(num_classes=3)
                model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
                model = model.eval().to(device)
                for name, (ids, labels, variants) in panels.items():
                    for scenario, mask_seed, mask, waves in variants:
                        guessed = predict(model, waves, mask, device)
                        if scenario == 'clean':
                            assert np.array_equal(guessed['linear'], guessed['coverage_pool'])
                        for group, method in zip(GROUPS[pair], ('linear', 'coverage_pool')):
                            row = collect(labels, ids, guessed[method], support=fold, panel=name, model_seed=seed,
                                          scenario=scenario, mask_seed=mask_seed, group=group)
                            if pair == 'AB':
                                rate = 0 if scenario == 'clean' else 40
                                assert row['confusion'] == prior_confusion[fold, name, seed, rate, mask_seed, method]
                            rows.append(row)
                            predictions[f'{fold}_{name}_{seed}_{scenario}_{mask_seed}_{group}'] = guessed[method]
            print(f'{device} | support={fold}, seed={seed} scored | {len(rows)}/288 rows', flush=True)
    assert len(rows) == len(predictions) == protocol['development']['planned_score_rows'] == 288
    write_json(OUT / 'stage2_results.json', rows)
    write_json(OUT / 'stage2_summary.json', summarize(rows))
    np.savez_compressed(OUT / 'stage2_predictions.npz', **predictions)


if __name__ == '__main__':
    main()
