"""Build a traceable PU pilot from independently acquired MAT files."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

root = Path(__file__).resolve().parent
files = sorted((root / 'extracted').glob('*/N15_M07_F10_*.mat'))
selected = []
for bearing, count in (('K002', 2), ('KA15', 2), ('KI14', 2)):
    candidates = [p for p in files if p.parent.name == bearing]
    if len(candidates) < count:
        raise SystemExit(f'{bearing}: need {count} complete N15_M07_F10 recordings, got {len(candidates)}')
    selected.extend(candidates[:count])

windows, metadata = [], []
for path in selected:
    content = loadmat(path, simplify_cells=True)[path.stem]
    channel = next(c for c in content['Y'] if c['Name'] == 'vibration_1')
    signal = np.asarray(channel['Data']).reshape(-1)
    if not np.isfinite(signal).all() or signal.size < 16384:
        raise ValueError(f'Invalid vibration data in {path}')
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    for index in range(16):
        start = index * 1024
        wave = signal[start:start + 1024].astype(np.float32)
        low, high = float(wave.min()), float(wave.max())
        if high == low:
            raise ValueError(f'Constant window in {path}')
        windows.append((wave - low) / (high - low))
        metadata.append({'window_id': len(windows)-1, 'bearing_id': path.parent.name,
                         'recording_id': path.stem, 'condition': 'N15_M07_F10',
                         'start': start, 'end_exclusive': start+1024,
                         'source_sha256': source_hash})
out = root / 'expanded_data'
out.mkdir(exist_ok=True)
np.save(out / 'windows.npy', np.stack(windows))
with (out / 'metadata.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=metadata[0].keys())
    writer.writeheader()
    writer.writerows(metadata)
print(json.dumps({'windows': len(windows), 'recordings': [str(p) for p in selected]}, indent=2))
