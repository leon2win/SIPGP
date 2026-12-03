"""Prepare and score the locked physical-bearing holdout for missing-data CoWS."""
import argparse
import hashlib
import json
import re
import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results_missing_final'
RAW = ROOT / 'missing_final_raw'
BEARINGS = {'K005': 0, 'K006': 0, 'KA01': 1, 'KA07': 1, 'KI01': 2, 'KI05': 2}
SOURCE_BEARINGS = ('KA22', 'KA30', 'KB23', 'KB24', 'KB27', 'KI17', 'KI18', 'KI21')
WINDOW_LENGTH = 1024
WINDOWS_PER_RECORD = 100
RECORDS_PER_BEARING = 3
MODEL_SEEDS = (1, 2, 3)
MASK_SEEDS = (120201, 120202, 120203, 120204, 120205)
SCENARIOS = {'clean': 0, 'block_20': 205, 'block_40': 410, 'two_blocks_40': 410}


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_json(path, contents):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(contents, indent=2) + '\n')
    temp.replace(path)


def prepare():
    from scipy.io import loadmat

    waves, labels, ids, manifest = [], [], [], []
    insufficient = []
    for bearing, label in BEARINGS.items():
        archive = RAW / f'{bearing}.prefix.rar'
        listing = subprocess.run(['bsdtar', '-tf', str(archive)], capture_output=True, text=True)
        members = [m for m in listing.stdout.splitlines()
                   if re.fullmatch(rf'{bearing}/N15_M07_F10_{bearing}_\d+\.mat', m)]
        complete = 0
        for member in members:
            command = subprocess.run(['bsdtar', '-xqOf', str(archive), member], capture_output=True)
            if command.returncode:
                continue
            payload = command.stdout
            try:
                channels = loadmat(BytesIO(payload), simplify_cells=True)[Path(member).stem]['Y']
                signal = np.asarray(next(c['Data'] for c in channels if c['Name'] == 'vibration_1')).ravel()
            except (ValueError, OSError, IndexError, KeyError, StopIteration):
                continue
            assert len(signal) >= 250000 and np.isfinite(signal).all(), (member, len(signal))
            data = signal[:WINDOW_LENGTH * WINDOWS_PER_RECORD].astype(np.float32)
            data = data.reshape(WINDOWS_PER_RECORD, WINDOW_LENGTH)
            assert (np.ptp(data, axis=1) > 0).all(), member
            waves.append(data)
            labels.extend([label] * len(data))
            ids.extend([bearing] * len(data))
            manifest.append({'bearing': bearing, 'label': label, 'record': member,
                             'channel': 'vibration_1', 'first_sample': 0, 'windows': len(data),
                             'source_samples': len(signal), 'sha256': hashlib.sha256(payload).hexdigest()})
            complete += 1
            if complete == RECORDS_PER_BEARING:
                break
        print(f'{bearing}: {complete}/{RECORDS_PER_BEARING} complete records', flush=True)
        if complete < RECORDS_PER_BEARING:
            insufficient.append(bearing)
    if insufficient:
        raise SystemExit(f'Need more archive data: {", ".join(insufficient)}')
    assert len({r['sha256'] for r in manifest}) == len(manifest) == 18
    np.savez_compressed(OUT / 'test.npz', waves=np.concatenate(waves), labels=labels, bearings=ids)
    write_json(OUT / 'manifest.json', manifest)


def train(device):
    import torch
    from missing_pool_augmentation import augmentation
    from missing_pool_pilot import CHECKPOINTS, fit, load_split

    weights = OUT / 'weights'
    weights.mkdir(exist_ok=True)
    for support in (0, 1):
        training, validation = [load_split(support, role) for role in ('train', 'validation')]
        training = augmentation(training, support)
        assert len(training) == 75
        for seed in MODEL_SEEDS:
            dest = weights / f'{support}_{seed}.pth'
            if dest.exists():
                continue
            source = CHECKPOINTS / f'wave_60_{seed}_original_lr0.03.pth'
            model, _ = fit((training, validation, validation), source, seed, False, device)
            temp = dest.with_suffix('.tmp')
            torch.save({name: value.cpu() for name, value in model.state_dict().items()}, temp)
            temp.replace(dest)
            print(f'{device}: support {support}, model seed {seed} saved', flush=True)


def make_cases(waves):
    from missing_pool_pilot import create_mask

    n, length = waves.shape
    yield 'clean', None, np.zeros_like(waves, dtype=bool)
    for scenario, count in list(SCENARIOS.items())[1:]:
        for seed in MASK_SEEDS:
            if scenario.startswith('block'):
                yield scenario, seed, create_mask(waves.shape, count, round(100 * count / length),
                                                  seed, 300, 'contiguous_block')
                continue
            rng = np.random.default_rng(np.random.SeedSequence([seed, 300, 40, 2]))
            half = count // 2
            starts = np.stack([np.sort(rng.choice(length - count + 1, 2, replace=False)) for _ in range(n)])
            starts[:, 1] += half
            indices = (starts[:, :, None] + np.arange(half)).reshape(n, count)
            mask = np.zeros_like(waves, dtype=bool)
            np.put_along_axis(mask, indices, True, axis=1)
            gaps = np.diff(mask.astype(np.int8), axis=1, prepend=0) == 1
            assert (mask.sum(axis=1) == count).all() and (gaps.sum(axis=1) == 2).all()
            yield scenario, seed, mask


def evaluate(device):
    import torch
    from cross_bearing_evaluate import ResNet1D
    from missing_pool_pilot import CHECKPOINTS, confusion, interpolate, load_split, masked_input, metrics, predict
    from missing_spectrum_pilot import covariance_band_energy

    with np.load(OUT / 'test.npz') as data:
        waves, labels, bearings = (data[key] for key in ('waves', 'labels', 'bearings'))
    indices = {name: bearings == name for name in BEARINGS}
    assert len(waves) == 1800 and all(subset.sum() == 300 for subset in indices.values())
    cases, masks = [], {}
    for scenario, seed, mask in make_cases(waves):
        observed_only = masked_input(waves, mask)
        filled = interpolate(observed_only, mask)
        band = covariance_band_energy(observed_only, mask)
        cases.append((scenario, seed, mask, filled, band))
        masks[f'{scenario}_{seed}'] = mask
    np.savez_compressed(OUT / 'masks.npz', **masks)
    weights = {f'{support}_{seed}': OUT / 'weights' / f'{support}_{seed}.pth'
               for support in (0, 1) for seed in MODEL_SEEDS}
    input_digests = {}
    for support in (0, 1):
        folder = ROOT / 'cross_bearing_data' / str(support)
        inputs = [folder / f for f in ('manifest.json', 'train.npz', 'validation.npz')]
        old = json.loads(inputs[0].read_text())
        assert set(BEARINGS).isdisjoint({r['bearing'] for r in old})
        input_digests.update({str(path.relative_to(ROOT)): digest(path) for path in inputs})
    assert set(BEARINGS).isdisjoint(SOURCE_BEARINGS)
    protocol = json.loads((OUT / 'protocol.json').read_text())
    assert protocol['test_bearings'] == BEARINGS
    assert protocol['missing_points'] == SCENARIOS
    assert protocol['mask_seeds'] == list(MASK_SEEDS) and protocol['model_seeds'] == list(MODEL_SEEDS)
    write_json(OUT / 'config.json', {'device': str(device), 'torch': str(torch.__version__),
                                   'protocol_sha256': digest(OUT / 'protocol.json'),
                                   'script_sha256': digest(Path(__file__)),
                                   'test_sha256': digest(OUT / 'test.npz'),
                                   'manifest_sha256': digest(OUT / 'manifest.json'),
                                   'masks_sha256': digest(OUT / 'masks.npz'),
                                   'pretrain_bearings': SOURCE_BEARINGS,
                                   'inputs_sha256': input_digests,
                                   'pretrain_sha256': {str(seed): digest(CHECKPOINTS / f'wave_60_{seed}_original_lr0.03.pth')
                                                       for seed in MODEL_SEEDS},
                                   'weights_sha256': {key: digest(path) for key, path in weights.items()}})
    rows = []
    predictions = {}

    def collect(support, model_seed, scenario, mask_seed, method, guessed):
        per_bearing = {name: {'correct': int((guessed[subset] == labels[subset]).sum()),
                              'support': int(subset.sum())} for name, subset in indices.items()}
        rows.append({'support_set': support, 'model_seed': model_seed, 'scenario': scenario,
                     'mask_seed': mask_seed, 'method': method, 'per_bearing': per_bearing,
                     **metrics(confusion(labels, guessed))})
        predictions[f'{support}_{model_seed}_{scenario}_{mask_seed}_{method}'] = guessed

    for support in (0, 1):
        train_waves, train_labels = [t.numpy() for t in load_split(support, 'train').tensors]
        train_waves = train_waves[:, 0]
        assert np.bincount(train_labels, minlength=3).tolist() == [5, 5, 5]
        train_bands = covariance_band_energy(train_waves, np.zeros_like(train_waves, dtype=bool))
        centers = np.stack([train_bands[train_labels == label].mean(axis=0) for label in range(3)])
        for scenario, mask_seed, _, _, bands in cases:
            guessed = np.abs(bands[:, None] - centers[None]).sum(axis=2).argmin(axis=1)
            collect(support, None, scenario, mask_seed, 'spectrum', guessed)

    for support in (0, 1):
        for model_seed in MODEL_SEEDS:
            model = ResNet1D.resnet50_1D(num_classes=3)
            state = torch.load(weights[f'{support}_{model_seed}'], map_location='cpu', weights_only=True)
            model.load_state_dict(state)
            model = model.eval().to(device)
            for scenario, mask_seed, mask, filled, _ in cases:
                guessed = predict(model, filled, mask, device)
                if scenario == 'clean':
                    assert np.array_equal(guessed['linear'], guessed['coverage_pool'])
                for method in ('linear', 'coverage_pool'):
                    collect(support, model_seed, scenario, mask_seed, method, guessed[method])
            write_json(OUT / 'results.json', rows)
            print(f'{device}: support {support}, model seed {model_seed} scored ({len(rows)}/224 rows)', flush=True)
    assert len(rows) == len(predictions) == 224
    np.savez_compressed(OUT / 'predictions.npz', **predictions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('prepare', 'train', 'evaluate'))
    step = parser.parse_args().step
    if step == 'prepare':
        prepare()
    else:
        import torch

        torch.set_num_threads(4)
        device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        (train if step == 'train' else evaluate)(device)
