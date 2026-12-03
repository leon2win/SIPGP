"""Test lost groups of consecutive samples with matched missing fractions."""
import json

import numpy as np

from missing_pool_pilot import OUT, ROOT, confusion, interpolate, masked_input, metrics
from missing_spectrum_pilot import covariance_band_energy, interpolated_autocovariance, load, uncorrected


def main():
    methods = (
        ('observed_pairs', covariance_band_energy),
        ('uncorrected', uncorrected),
        ('linear_autocovariance', interpolated_autocovariance),
    )
    results = []
    for fold in (0, 1):
        folder = ROOT / 'cross_bearing_data' / str(fold)
        train, train_labels = load(folder, 'train')
        training = covariance_band_energy(train, np.zeros_like(train, dtype=bool))
        centers = np.stack([training[train_labels == label].mean(axis=0) for label in range(3)])
        for split, path in (('reciprocal', folder), ('extra', ROOT / 'fusion_new_data')):
            test, test_labels = load(path, 'test')
            for packet in (8, 32, 128):
                for rate in (25, 50):
                    for seed in (701, 702, 703):
                        rng = np.random.default_rng(np.random.SeedSequence([seed, packet, rate, 100 if split == 'extra' else fold]))
                        n_packets = test.shape[1] // packet
                        count = n_packets * rate // 100
                        lost = np.argpartition(rng.random((len(test), n_packets)), count - 1, axis=1)[:, :count]
                        packet_mask = np.zeros((len(test), n_packets), dtype=bool)
                        np.put_along_axis(packet_mask, lost, True, axis=1)
                        mask = np.repeat(packet_mask, packet, axis=1)
                        assert (mask.sum(axis=1) == test.shape[1] * rate // 100).all()
                        filled = masked_input(test, mask)
                        linear = interpolate(filled, mask)
                        for name, method in methods:
                            features = method(linear if name == 'linear_autocovariance' else filled, mask)
                            prediction = abs(features[:, None] - centers[None]).sum(axis=2).argmin(axis=1)
                            results.append({'fold': fold, 'split': split, 'packet_samples': packet,
                                            'rate': rate, 'seed': seed, 'method': name,
                                            **metrics(confusion(test_labels, prediction))})
    assert len(results) == 216
    with (OUT / 'packet_sensitivity.json').open('x') as handle:
        json.dump(results, handle, indent=2)


if __name__ == '__main__':
    main()
