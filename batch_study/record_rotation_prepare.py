"""Build two cyclic recording splits from verified PU MAT files."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'record_rotation_data'
ROLES = ('train', 'validation', 'test')


def main():
    prior = json.loads((ROOT / 'independent_data/manifest.json').read_text())
    records = {}
    statistics = []
    for row in prior:
        path = ROOT / 'independent_raw' / row['bearing'] / row['recording']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
        content = loadmat(path, simplify_cells=True)[path.stem]
        signal = np.asarray(next(c['Data'] for c in content['Y'] if c['Name'] == 'vibration_1')).reshape(-1)
        raw = signal[:102400].astype(np.float32).reshape(100, 1024)
        assert raw.shape == (100, 1024) and np.isfinite(raw).all()
        low = raw.min(axis=1, keepdims=True)
        span = raw.max(axis=1, keepdims=True) - low
        assert np.all(span > 0)
        windows = (raw - low) / span
        old = np.load(ROOT / 'independent_data' / f"{row['split']}.npz")
        assert np.array_equal(windows[:row['windows']], old['waves'][old['labels'] == row['label']])
        records[row['label'], row['split']] = (row, windows)
        centered = raw - raw.mean(axis=1, keepdims=True)
        relative_rms = np.sqrt(np.mean((windows - windows.mean(axis=1, keepdims=True))**2, axis=1))
        statistics.append({**row, 'diagnostic_windows': len(windows),
                           'median_raw_ac_rms': float(np.median(np.sqrt(np.mean(centered**2, axis=1)))),
                           'median_normalized_ac_rms': float(np.median(relative_rms))})

    OUTPUT.mkdir(exist_ok=False)
    (OUTPUT / 'signal_statistics.json').write_text(json.dumps(statistics, indent=2))
    for rotation in (1, 2):
        folder = OUTPUT / str(rotation)
        folder.mkdir()
        manifest = []
        for i, role in enumerate(ROLES):
            waves, labels = [], []
            count = 5 if role == 'train' else 100
            for label in range(3):
                row, windows = records[label, ROLES[(i + rotation) % 3]]
                waves.append(windows[:count])
                labels.extend([label] * count)
                manifest.append({**row, 'split': role, 'windows': count})
            np.savez(folder / f'{role}.npz', waves=np.concatenate(waves), labels=np.array(labels))
        assert len({r['sha256'] for r in manifest}) == 9
        (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
