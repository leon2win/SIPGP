"""Create recording-disjoint target windows and record provenance."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat

root = Path(__file__).resolve().parent
out = root / 'independent_data'
out.mkdir(exist_ok=False)
records = {
    'K001': [9, 15, 20],
    'KA16': [9, 12, 14],
    'KI16': [5, 6, 20],
}
manifest = []
for split_index, split in enumerate(('train', 'validation', 'test')):
    all_waves, all_labels = [], []
    count = 5 if split == 'train' else 100
    for label, (bearing, numbers) in enumerate(records.items()):
        path = root / 'independent_raw' / bearing / f'N15_M07_F10_{bearing}_{numbers[split_index]}.mat'
        content = loadmat(path, simplify_cells=True)[path.stem]
        channel = next(c for c in content['Y'] if c['Name'] == 'vibration_1')
        signal = np.asarray(channel['Data']).reshape(-1)
        assert len(signal) >= count*1024 and np.isfinite(signal).all()
        for i in range(count):
            wave = signal[i*1024:(i+1)*1024].astype(np.float32)
            low, high = wave.min(), wave.max()
            assert high > low
            all_waves.append((wave-low)/(high-low)); all_labels.append(label)
        manifest.append({'split': split, 'bearing': bearing, 'label': label, 'recording': path.name,
                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'windows': count,
                         'window_length': 1024})
    np.savez(out / f'{split}.npz', waves=np.stack(all_waves), labels=np.array(all_labels))
assert len({x['sha256'] for x in manifest}) == 9
(out/'manifest.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
