"""Compare interpolated FFT with an FFT of validity-normalized autocovariance."""
import json

import numpy as np

from missing_pool_pilot import OUT, ROOT, cases, confusion, metrics, band_energy


def covariance_band_energy(filled, missing, correct_pairs=True):
    observed = (~missing).astype(np.float64)
    count = observed.sum(axis=1, keepdims=True)
    centered = (filled - filled.sum(axis=1, keepdims=True) / count) * observed
    length = filled.shape[1]
    lag_limit = length // 8
    spectrum = np.fft.rfft(centered, n=2*length)
    sums = np.fft.irfft(abs(spectrum)**2)[:, :lag_limit+1]
    if correct_pairs:
        validity = np.fft.rfft(observed, n=2*length)
        pairs = np.rint(np.fft.irfft(abs(validity)**2)[:, :lag_limit+1])
    else:
        pairs = count - np.arange(lag_limit + 1) * count / length
    covariance = np.divide(sums, pairs, out=np.zeros_like(sums), where=pairs > 0)
    covariance *= np.hanning(2 * lag_limit + 1)[lag_limit:]
    symmetric = np.zeros_like(filled, dtype=np.float64)
    symmetric[:, :lag_limit+1] = covariance
    symmetric[:, -lag_limit:] = covariance[:, :0:-1]
    power = np.maximum(0, np.fft.rfft(symmetric).real[:, 1:])
    bands = power.reshape(len(filled), 8, -1).sum(axis=2)
    energy = bands / bands.sum(axis=1, keepdims=True)
    assert np.isfinite(energy).all() and np.allclose(energy.sum(axis=1), 1)
    return energy


def load(folder, role):
    with np.load(folder / f'{role}.npz') as data:
        return data['waves'], data['labels']


def uncorrected(filled, missing):
    return covariance_band_energy(filled, missing, correct_pairs=False)


def interpolated_autocovariance(filled, missing):
    return covariance_band_energy(filled, np.zeros_like(missing), correct_pairs=False)


def main(output):
    clean_mask = lambda x: np.zeros_like(x, dtype=bool)
    methods = (
        ('frequency_lag', covariance_band_energy, False),
        ('frequency_lag_uncorrected', uncorrected, False),
        ('frequency_lag_linear', interpolated_autocovariance, True),
        ('frequency_linear', lambda x, _: band_energy(x), True),
    )
    rows = []
    for fold in (0, 1):
        folder = ROOT / 'cross_bearing_data' / str(fold)
        train, train_labels = load(folder, 'train')
        for split, path in (('reciprocal', folder), ('extra', ROOT / 'fusion_new_data')):
            test, labels = load(path, 'test')
            variants = cases(test, split, fold)
            for name, extractor, use_linear in methods:
                tr = extractor(train, clean_mask(train))
                centers = np.stack([tr[train_labels == label].mean(axis=0) for label in range(3)])
                for rate, mode, mask_seed, mask, filled, linear in variants:
                    bands = extractor(linear if use_linear else filled, mask)
                    pred = np.abs(bands[:, None] - centers[None]).sum(axis=2).argmin(axis=1)
                    rows.append({'fold': fold, 'split': split, 'method': name,
                                 'rate': rate, 'mode': mode, 'mask_seed': mask_seed, **metrics(confusion(labels, pred))})
    assert len(rows) == 496
    with (OUT / output).open('x') as handle:
        json.dump(rows, handle, indent=2)


if __name__ == '__main__':
    main('frequency_controls.json')
