"""A nearest-centroid baseline using eight fixed fractional frequency bands."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def band_energy(waves):
    centered = waves - waves.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(centered * np.hanning(waves.shape[1]), axis=1))[:, 1:]**2
    bands = power.reshape(len(waves), 8, -1).sum(axis=2)
    return bands / bands.sum(axis=1, keepdims=True)


def main():
    results = []
    for rotation in (0, 1, 2):
        folder = ROOT / 'independent_data' if rotation == 0 else ROOT / 'record_rotation_data' / str(rotation)
        with np.load(folder / 'train.npz') as train, np.load(folder / 'test.npz') as test:
            tr, te = band_energy(train['waves']), band_energy(test['waves'])
            centroids = np.stack([tr[train['labels'] == k].mean(axis=0) for k in range(3)])
            distance = np.abs(te[:, None] - centroids[None]).sum(axis=2)
            confusion = np.zeros((3, 3), dtype=int)
            np.add.at(confusion, (test['labels'], distance.argmin(axis=1)), 1)
        assert (confusion.sum(axis=1) == 100).all()
        f1 = 2 * confusion.diagonal() / (confusion.sum(axis=0) + confusion.sum(axis=1))
        results.append({'rotation': rotation, 'accuracy': float(confusion.trace() / 300),
                        'macro_f1': float(f1.mean()), 'confusion': confusion.tolist()})
    with (ROOT / 'record_rotation_data' / 'spectrum_baseline.json').open('x') as out:
        json.dump(results, out, indent=2)
    print(json.dumps(results))


if __name__ == '__main__':
    main()
