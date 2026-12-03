"""Paired matched-mask evaluation of coverage-weighted CoWS pooling."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from cross_bearing_evaluate import ROOT, fit, load_split
from missing_stage1 import CHECKPOINTS, MASK_SEEDS, MODEL_SEEDS, MODES, RATES, create_mask, masked_input, metrics
from record_rotation_spectrum import band_energy

OUT = ROOT / 'results_missing_pool_pilot'
STEM = ('conv1', 'bn1', 'relu', 'maxpool', 'layer1', 'layer2', 'layer3', 'layer4')


def interpolate(filled, missing):
    positions = np.arange(filled.shape[1])
    result = filled.copy()
    for x, invalid in zip(result, missing):
        observed = ~invalid
        x[invalid] = np.interp(positions[invalid], positions[observed], x[observed])
    assert np.array_equal(result[~missing], filled[~missing])
    return result


def gated_pool(features, observed):
    bins = F.adaptive_avg_pool1d(observed, features.shape[-1])
    # Average five nearby bins, roughly 160 original samples with this encoder.
    weights = F.avg_pool1d(bins, 5, stride=1, padding=2, count_include_pad=False)
    return (features * weights).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1e-8)


@torch.inference_mode()
def predict(model, waves, missing, device):
    scores = {key: [] for key in ('linear', 'coverage_pool', 'shifted_pool')}
    for i in range(0, len(waves), 256):
        features = torch.from_numpy(waves[i:i+256, None, :]).to(device)
        observed = torch.from_numpy((~missing[i:i+256, None, :]).astype(np.float32)).to(device)
        for layer in STEM:
            features = getattr(model, layer)(features)
        encodings = {
            'linear': model.avgpool(features).flatten(1),
            'coverage_pool': gated_pool(features, observed),
            'shifted_pool': gated_pool(features, observed.roll(waves.shape[-1] // 2, dims=-1)),
        }
        for key, embedding in encodings.items():
            scores[key].append(model.fc(embedding).argmax(dim=1).cpu().numpy())
    return {key: np.concatenate(predictions) for key, predictions in scores.items()}


def confusion(labels, predictions):
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (labels, predictions), 1)
    assert np.array_equal(matrix.sum(axis=1), np.bincount(labels))
    return matrix


def cases(waves, split, split_id):
    """Use the saved Stage 1 masks except on the extra held-out bearings."""
    saved = None
    if split == 'reciprocal':
        saved = np.load(ROOT / 'results_missing_stage1' / f'fold_{split_id}_masks.npz')
    items = [(0, 'clean', None, np.zeros_like(waves, dtype=bool))]
    for rate in RATES:
        count = round(rate * waves.shape[-1] / 100)
        for mode in MODES:
            for seed in MASK_SEEDS:
                key = f'{mode}_{rate}_{seed}'
                mask = saved[key] if saved is not None else create_mask(waves.shape, count, rate, seed, 100, mode)
                assert mask.shape == waves.shape and (mask.sum(axis=1) == count).all()
                items.append((rate, mode, seed, mask))
    if saved is not None:
        saved.close()
    return [(rate, mode, seed, mask, filled, interpolate(filled, mask))
            for rate, mode, seed, mask in items
            for filled in [masked_input(waves, mask)]]


def add_metrics(rows, labels, predictions, **settings):
    for method, pred in predictions.items():
        rows.append({**settings, 'method': method, **metrics(confusion(labels, pred))})


def main():
    torch.set_num_threads(4)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    OUT.mkdir()
    prior = json.loads((ROOT / 'results_missing_stage1' / 'results.json').read_text())
    clean_ref = {(row['fold'], row['model_seed']): row['confusion'] for row in prior
                 if row['mode'] == 'clean' and row['method'] == 'cows'}

    with np.load(ROOT / 'fusion_new_data' / 'test.npz') as data:
        extra_test = TensorDataset(torch.from_numpy(data['waves'][:, None, :]),
                                   torch.from_numpy(data['labels']).long())
    rows = []
    extra_cases = cases(extra_test.tensors[0][:, 0].numpy(), 'extra', 0)
    for fold in (0, 1):
        datasets = [load_split(fold, role) for role in ('train', 'validation', 'test')]
        train_x, train_y = (t.numpy() for t in datasets[0].tensors)
        train_bands = band_energy(train_x[:, 0])
        centers = np.stack([train_bands[train_y == label].mean(axis=0) for label in range(3)])
        splits = {
            'reciprocal': (datasets[2].tensors[1].numpy(),
                           cases(datasets[2].tensors[0][:, 0].numpy(), 'reciprocal', fold)),
            'extra': (extra_test.tensors[1].numpy(), extra_cases),
        }
        for name, (labels, variants) in splits.items():
            for rate, mode, mask_seed, _, filled, linear in variants:
                guesses = {}
                for method, waves in (('frequency_zero', filled), ('frequency_linear', linear)):
                    guesses[method] = np.abs(band_energy(waves)[:, None] - centers[None]).sum(axis=2).argmin(axis=1)
                add_metrics(rows, labels, guesses, fold=fold, split=name, model_seed=None,
                            rate=rate, mode=mode, mask_seed=mask_seed)

        for model_seed in MODEL_SEEDS:
            checkpoint = CHECKPOINTS / f'wave_60_{model_seed}_original_lr0.03.pth'
            model, _ = fit(datasets, checkpoint, model_seed, False, device)
            model.eval()
            for name, (labels, variants) in splits.items():
                for rate, mode, mask_seed, mask, filled, linear in variants:
                    guesses = predict(model, linear, mask, device)
                    if mode == 'clean':
                        assert all(np.array_equal(guesses['linear'], arr) for arr in guesses.values())
                        if name == 'reciprocal':
                            assert confusion(labels, guesses['linear']).tolist() == clean_ref[fold, model_seed]
                        guesses['zero'] = guesses['linear']
                    else:
                        with torch.inference_mode():
                            guesses['zero'] = np.concatenate(
                                [model(torch.from_numpy(w[:, None]).to(device)).argmax(1).cpu().numpy()
                                 for w in np.array_split(filled, (len(filled) + 255) // 256)])
                    add_metrics(rows, labels, guesses, fold=fold, split=name,
                                model_seed=model_seed, rate=rate, mode=mode, mask_seed=mask_seed)
            path = OUT / 'results.json'
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps({'device': str(device), 'results': rows}, indent=2))
            tmp.replace(path)
            print(f'fold {fold} model seed {model_seed}: {len(rows)} rows saved', flush=True)
    assert len(rows) == 4 * 31 * (2 + 3 * 4)


if __name__ == '__main__':
    main()
