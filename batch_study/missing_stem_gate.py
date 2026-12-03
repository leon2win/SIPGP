"""Test a first-layer observation gate on top of gap-aware pooling."""
import json

import numpy as np
import torch
from torch.nn import functional as F

from missing_pool_augmentation import augmentation
from missing_pool_pilot import (
    CHECKPOINTS, MODEL_SEEDS, ROOT, STEM, add_metrics, cases, fit, gated_pool, load_split,
)

OUTPUT = ROOT / 'results_missing_stem_gate'
METHODS = ('linear', 'coverage_pool', 'stem_gate_and_pool')


def local_coverage(observed, convolution):
    size = convolution.kernel_size[0]
    kernel = observed.new_ones((1, 1, size))
    geometry = {
        'stride': convolution.stride,
        'padding': convolution.padding,
        'dilation': convolution.dilation,
    }
    valid = F.conv1d(observed, kernel, **geometry)
    # Padding at the physical window boundary is part of the original convolution.
    possible = F.conv1d(torch.ones_like(observed[:1]), kernel, **geometry)
    return valid / possible.clamp_min(1)


@torch.inference_mode()
def predict(model, waves, missing, device):
    results = {method: [] for method in METHODS}
    for start in range(0, len(waves), 256):
        batch = slice(start, start + 256)
        x = torch.from_numpy(waves[batch, None]).to(device)
        observed = torch.from_numpy((~missing[batch, None]).astype(np.float32)).to(device)
        stem = model.relu(model.bn1(model.conv1(x)))
        coverage = local_coverage(observed, model.conv1)
        assert stem.shape[-1] == coverage.shape[-1]
        standard, gated = stem, stem * coverage
        if not missing[batch].any():
            assert torch.equal(coverage, torch.ones_like(coverage))
            for name in STEM[3:]:
                standard = getattr(model, name)(standard)
            gated = standard
        else:
            for name in STEM[3:]:
                layer = getattr(model, name)
                standard, gated = layer(standard), layer(gated)
        feature_vectors = {
            'linear': model.avgpool(standard).flatten(1),
            'coverage_pool': gated_pool(standard, observed),
            'stem_gate_and_pool': gated_pool(gated, observed),
        }
        for method, vector in feature_vectors.items():
            results[method].append(model.fc(vector).argmax(1).cpu().numpy())
    return {method: np.concatenate(predictions) for method, predictions in results.items()}


def relevant_cases(waves, split, fold):
    return [row for row in cases(waves, split, fold) if row[1] == 'clean' or
            (row[1] == 'contiguous_block' and row[0] in (20, 40))]


def main():
    torch.set_num_threads(4)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    OUTPUT.mkdir()
    prior = json.loads((ROOT / 'results_missing_pool_pilot' / 'augmented_40pct.json').read_text())['results']
    previous = {(r['split'], r['fold'], r['model_seed'], r['rate'], r['mask_seed'], r['method']): r['confusion']
                for r in prior if r['method'] in ('linear', 'coverage_pool')}
    assert len(previous) == 144
    with np.load(ROOT / 'fusion_new_data' / 'test.npz') as data:
        extra_cases = relevant_cases(data['waves'], 'extra', 0)
        extra_labels = data['labels']
    rows = []
    for fold in (0, 1):
        train, validation, test = [load_split(fold, role) for role in ('train', 'validation', 'test')]
        training = augmentation(train, fold)
        assert len(training) == 75
        test_x, test_y = test.tensors
        by_split = {'reciprocal': (test_y.numpy(), relevant_cases(test_x[:, 0].numpy(), 'reciprocal', fold)),
                    'extra': (extra_labels, extra_cases)}
        for seed in MODEL_SEEDS:
            checkpoint = CHECKPOINTS / f'wave_60_{seed}_original_lr0.03.pth'
            model, _ = fit((training, validation, test), checkpoint, seed, False, device)
            model.eval()
            for split, (labels, variants) in by_split.items():
                assert len(variants) == 11
                for rate, mode, mask_seed, missing, _, linear in variants:
                    predictions = predict(model, linear, missing, device)
                    if rate == 0:
                        assert all(np.array_equal(v, predictions['linear']) for v in predictions.values())
                    add_metrics(rows, labels, predictions, fold=fold, split=split, model_seed=seed,
                                rate=rate, mode=mode, mask_seed=mask_seed)
                    for row in rows[-len(METHODS):]:
                        key = (split, fold, seed, rate, mask_seed, row['method'])
                        if key in previous:
                            assert row['confusion'] == previous[key], key
            partial = OUTPUT / 'results.tmp'
            partial.write_text(json.dumps({'device': str(device), 'results': rows}, indent=2))
            partial.replace(OUTPUT / 'results.json')
            print(f'fold={fold} seed={seed}: saved {len(rows)} rows', flush=True)
    assert len(rows) == 396


if __name__ == '__main__':
    main()
