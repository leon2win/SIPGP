"""Check if coverage pooling adds value to block-augmented CoWS on unseen gap lengths."""
import json

import numpy as np
import torch
from torch.utils.data import TensorDataset

from missing_pool_pilot import OUT, ROOT, CHECKPOINTS, MODEL_SEEDS, add_metrics, cases, create_mask, fit, interpolate, load_split, masked_input, predict


def augmentation(dataset, fold):
    waves, labels = dataset.tensors
    clean = waves[:, 0].numpy()
    augmented = [waves]
    for rate in (10, 20):
        for seed in (4021, 4022):
            mask = create_mask(clean.shape, round(clean.shape[1] * rate / 100),
                               rate, seed, fold, 'contiguous_block')
            linear = interpolate(masked_input(clean, mask), mask)
            augmented.append(torch.from_numpy(linear[:, None, :]))
    return TensorDataset(torch.cat(augmented), labels.repeat(len(augmented)))


def main():
    torch.set_num_threads(4)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    with np.load(ROOT / 'fusion_new_data' / 'test.npz') as data:
        extra_x, extra_y = data['waves'], data['labels']
    extra_cases = cases(extra_x, 'extra', 0)
    rows = []
    for fold in (0, 1):
        train, validation, test = [load_split(fold, role) for role in ('train', 'validation', 'test')]
        training = augmentation(train, fold)
        assert len(training) == 75
        data = (training, validation, test)
        test_x, test_y = test.tensors
        splits = {'reciprocal': (test_y.numpy(), cases(test_x[:, 0].numpy(), 'reciprocal', fold)),
                  'extra': (extra_y, extra_cases)}
        for model_seed in MODEL_SEEDS:
            checkpoint = CHECKPOINTS / f'wave_60_{model_seed}_original_lr0.03.pth'
            model, _ = fit(data, checkpoint, model_seed, False, device)
            model.eval()
            for name, (labels, variants) in splits.items():
                for rate, mode, mask_seed, mask, _, linear in variants:
                    if mode != 'clean' and (mode != 'contiguous_block' or rate != 40):
                        continue
                    guesses = predict(model, linear, mask, device)
                    add_metrics(rows, labels, guesses, fold=fold, split=name, model_seed=model_seed,
                                rate=rate, mode=mode, mask_seed=mask_seed)
            print(f'fold {fold} model seed {model_seed}: {len(rows)} scores', flush=True)
    assert len(rows) == 216
    with (OUT / 'augmented_40pct.json').open('x') as handle:
        json.dump({'training_block_pct': [10, 20], 'test_block_pct': 40, 'results': rows}, handle, indent=2)


if __name__ == '__main__':
    main()
