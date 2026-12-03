"""Paired test-only missingness probes on the existing PU bearing-disjoint splits."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from cross_bearing_evaluate import ROOT, confusion, fit, load_split
from record_rotation_spectrum import band_energy

RATES = (10, 20, 40)
MASK_SEEDS = (120201, 120202, 120203, 120204, 120205)
MODEL_SEEDS = (1, 2, 3)
MODES = ('random_points', 'contiguous_block')
CHECKPOINTS = ROOT / 'results_cross_bearing_pretrain'
RESULTS = ROOT / 'results_missing_stage1'


def digest(path):
    return hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest()


def create_mask(shape, count, rate, seed, fold, mode):
    n, length = shape
    rng = np.random.default_rng(np.random.SeedSequence([seed, fold, rate, MODES.index(mode)]))
    if mode == 'random_points':
        indices = np.argpartition(rng.random(shape), count - 1, axis=1)[:, :count]
    else:
        indices = rng.integers(0, length - count + 1, size=(n, 1)) + np.arange(count)
        assert (np.diff(indices, axis=1) == 1).all()
    mask = np.zeros(shape, dtype=bool)
    np.put_along_axis(mask, indices, True, axis=1)
    assert (mask.sum(axis=1) == count).all()
    return mask


def masked_input(waves, mask):
    # Recompute normalization from observed points only, then fill missing positions.
    low = np.where(mask, np.inf, waves).min(axis=1, keepdims=True)
    high = np.where(mask, -np.inf, waves).max(axis=1, keepdims=True)
    assert (high > low).all()
    filled = np.where(mask, 0.0, (waves - low) / (high - low))
    assert (filled[mask] == 0).all() and np.isfinite(filled).all()
    return filled


def metrics(matrix):
    support = matrix.sum(axis=1)
    tp = matrix.diagonal()
    return {'accuracy': float(tp.sum() / support.sum()),
            'macro_f1': float((2 * tp / (support + matrix.sum(axis=0))).mean()),
            'recall': (tp / support).tolist(), 'confusion': matrix.tolist()}


def main():
    torch.set_num_threads(4)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    RESULTS.mkdir(exist_ok=False)
    previous_cows = json.loads((ROOT / 'results_cross_bearing/results.json').read_text())
    previous_spectrum = json.loads((ROOT / 'cross_bearing_data/spectrum.json').read_text())
    config = {
        'device': str(device), 'torch': str(torch.__version__), 'numpy': np.__version__,
        'stage': 'test_only_missingness', 'folds': {}, 'missing_nominal_pct': RATES,
        'mask_seeds': MASK_SEEDS, 'model_seeds': MODEL_SEEDS,
        'mask_true_means': 'missing', 'mask_mode': 'one nonwrapping block or uniform points without replacement per window',
        'normalization': 'observed-only per-window min-max, then zero fill',
        'training': {'target_labels_per_class': 5, 'finetune_epochs': 40, 'backbone_lr': .001,
                     'classifier_lr': .01, 'pretrain_lr': .03,
                     'model_selection': 'best clean validation accuracy, later epoch breaks ties'},
        'checkpoints_sha256': {str(seed): digest(CHECKPOINTS / f'wave_60_{seed}_original_lr0.03.pth') for seed in MODEL_SEEDS},
        'primary_metric': 'macro_f1',
        'pilot_decision': 'persistent practical block penalty if block macro F1 is at least 3 percentage points below point-loss macro F1 on both splits at two or more rates',
        'spectrum_baseline': 'same eight-band relative energies and L1 nearest centroid as prior experiment',
    }
    for fold in (0, 1):
        folder = ROOT / 'cross_bearing_data' / str(fold)
        manifest = json.loads((folder / 'manifest.json').read_text())
        support = {r['bearing'] for r in manifest if r['split'] in ('train', 'validation')}
        test = {r['bearing'] for r in manifest if r['split'] == 'test'}
        assert support.isdisjoint(test)
        config['folds'][str(fold)] = {'train_validation_bearings': sorted(support), 'test_bearings': sorted(test),
                                     'inputs_sha256': {name: digest(folder / name) for name in
                                                       ('manifest.json', 'train.npz', 'validation.npz', 'test.npz')}}
    (RESULTS / 'config.json').write_text(json.dumps(config, indent=2))
    print(f'Configuration saved on {device}', flush=True)

    results = []
    for fold in (0, 1):
        train, val, test = datasets = [load_split(fold, role) for role in ('train', 'validation', 'test')]
        train_wave, train_y = train.tensors
        test_wave, test_y = test.tensors
        clean = test_wave[:, 0].numpy()
        labels = test_y.numpy()
        assert np.array_equal(np.bincount(train_y.numpy()), [5, 5, 5])
        masks = {'clean': np.zeros_like(clean, dtype=bool)}
        scenarios = [('clean', 'clean', 0, 0, None)]
        for mode in MODES:
            for rate in RATES:
                count = round(rate * clean.shape[1] / 100)
                for mask_seed in MASK_SEEDS:
                    key = f'{mode}_{rate}_{mask_seed}'
                    masks[key] = create_mask(clean.shape, count, rate, mask_seed, fold, mode)
                    scenarios.append((key, mode, rate, count, mask_seed))
        np.savez_compressed(RESULTS / f'fold_{fold}_masks.npz', **masks)
        print(f'Fold {fold}: {len(masks)} masks saved for {len(clean)} windows', flush=True)
        inputs = {'clean': clean}
        for key, *_ in scenarios[1:]:
            inputs[key] = masked_input(clean, masks[key])
        assert np.array_equal(masked_input(clean, masks['clean']), clean)
        train_features = band_energy(train_wave[:, 0].numpy())
        centers = np.stack([train_features[train_y.numpy() == k].mean(axis=0) for k in range(3)])
        for model_seed in (None, *MODEL_SEEDS):
            method = 'frequency' if model_seed is None else 'cows'
            if model_seed is not None:
                checkpoint = CHECKPOINTS / f'wave_60_{model_seed}_original_lr0.03.pth'
                model, _ = fit(datasets, checkpoint, model_seed, False, device)
            for key, mode, rate, count, mask_seed in scenarios:
                waves = inputs[key]
                if method == 'frequency':
                    near = np.abs(band_energy(waves)[:, None] - centers[None]).sum(axis=2).argmin(axis=1)
                    matrix = np.zeros((3, 3), dtype=int)
                    np.add.at(matrix, (labels, near), 1)
                else:
                    loader = DataLoader(TensorDataset(torch.from_numpy(waves[:, None, :]), test_y), batch_size=256)
                    matrix = confusion(model, loader, device)
                assert np.array_equal(matrix.sum(axis=1), np.bincount(labels))
                if mode == 'clean':
                    prior = (next(r for r in previous_spectrum if r['fold'] == fold) if method == 'frequency'
                             else next(r for r in previous_cows if r['fold'] == fold and
                                       r['seed'] == model_seed and r['method'] == 'original' and not r['frozen']))
                    assert matrix.tolist() == prior['confusion'], (fold, method, model_seed, matrix, prior['confusion'])
                results.append({'fold': fold, 'method': method, 'model_seed': model_seed,
                                'mode': mode, 'nominal_pct': rate, 'missing_points': count,
                                'mask_seed': mask_seed, 'mask_key': key, **metrics(matrix)})
            (RESULTS / 'results.json').write_text(json.dumps(results, indent=2))
            print(f'Fold {fold}: {method} seed {model_seed} done ({len(results)} results)', flush=True)
    assert len(results) == 248


if __name__ == '__main__':
    main()
