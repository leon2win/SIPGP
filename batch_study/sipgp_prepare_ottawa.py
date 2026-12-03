"""Create the locked 15-bearing holdout from the official Ottawa MAT files."""
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

from missing_final_validation import digest, write_json

ROOT = Path(__file__).resolve().parent / 'results_attention_pool_fusion'
OUT = ROOT / 'revalidation'


def main():
    manifest = json.loads((ROOT / 'ottawa_holdout_manifest.json').read_text())
    waves, labels, ids, provenance = [], [], [], []
    for row in manifest:
        path = OUT / 'ottawa_raw' / row['filename']
        assert path.stat().st_size == row['bytes'] and digest(path) == row['sha256'], path
        data = loadmat(path, variable_names=[path.stem])[path.stem]
        assert data.shape == (420000, 5), (path, data.shape)
        acceleration = data[:, 0]
        assert np.isfinite(acceleration).all(), path
        resampled = resample_poly(acceleration, 32, 21)
        assert len(resampled) == 640000, path
        windows = resampled[:102400].astype(np.float32).reshape(100, 1024)
        assert np.isfinite(windows).all() and (np.ptp(windows, axis=1) > 0).all(), path
        waves.append(windows)
        labels.extend([row['label']] * len(windows))
        bearing = f'UO{row["bearing_id"]:02d}'
        ids.extend([bearing] * len(windows))
        provenance.append({'bearing': bearing, 'filename': path.name, 'raw_sha256': row['sha256'],
                           'label': row['label'], 'channel': 'first column, acceleration',
                           'sample_rates_hz': [42000, 64000], 'windows': len(windows)})
    assert len(set(ids)) == 15 and np.bincount(labels).tolist() == [500, 500, 500]
    target = OUT / 'ottawa_test.npz'
    np.savez_compressed(target, waves=np.concatenate(waves), labels=labels, bearings=ids)
    write_json(OUT / 'ottawa_prepared.json', {'sha256': digest(target), 'records': provenance,
                                             'source': 'https://data.mendeley.com/datasets/y2px5tg92h/5',
                                             'window_length': 1024, 'windows_overlap': 0})
    print('Prepared 1,500 windows from 15 SHA256-verified Ottawa recordings.', flush=True)


if __name__ == '__main__':
    main()
