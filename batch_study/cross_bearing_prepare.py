"""Build two reciprocal PU splits with disjoint target train and test bearings."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from record_rotation_spectrum import band_energy

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'cross_bearing_data'
GROUPS = (('K002', 'KA15', 'KI14'), ('K001', 'KA16', 'KI16'))


def main():
    records = {}
    for bearing in sum(GROUPS, ()):
        paths = sorted(ROOT.glob(f'*/{bearing}/N15_M07_F10_{bearing}_*.mat'),
                       key=lambda p: int(p.stem.split('_')[-1]))
        assert len(paths) == (2 if bearing in GROUPS[0] else 3)
        records[bearing] = []
        for path in paths:
            data = loadmat(path, simplify_cells=True)[path.stem]['Y']
            signal = np.asarray(next(c['Data'] for c in data if c['Name'] == 'vibration_1'))
            raw = signal.reshape(-1)[:102400].astype(np.float32).reshape(100, 1024)
            span = np.ptp(raw, axis=1, keepdims=True)
            assert np.isfinite(raw).all() and np.all(span > 0)
            waves = (raw - raw.min(axis=1, keepdims=True)) / span
            records[bearing].append((path, hashlib.sha256(path.read_bytes()).hexdigest(), waves))
    assert len({sha for bearing_records in records.values() for _, sha, _ in bearing_records}) == 15

    OUT.mkdir()
    spectrum = []
    for fold in (0, 1):
        folder = OUT / str(fold)
        folder.mkdir()
        manifest, splits = [], {}
        for role in ('train', 'validation', 'test'):
            bearings = GROUPS[1 - fold] if role == 'test' else GROUPS[fold]
            chunks, labels = [], []
            for label, bearing in enumerate(bearings):
                group = records[bearing]
                chosen = {'train': group[:1], 'validation': group[1:], 'test': group}[role]
                count = 5 if role == 'train' else 100
                for path, sha, waves in chosen:
                    chunks.append(waves[:count])
                    labels.extend([label] * count)
                    manifest.append({'split': role, 'bearing': bearing, 'label': label, 'record': path.name,
                                     'sha256': sha, 'windows': count})
            splits[role] = (np.concatenate(chunks), np.array(labels))
            np.savez(folder / f'{role}.npz', waves=splits[role][0], labels=splits[role][1])
        (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        train, y_train = splits['train']
        test, y_test = splits['test']
        features = band_energy(train)
        centers = np.stack([features[y_train == k].mean(axis=0) for k in range(3)])
        pred = np.abs(band_energy(test)[:, None] - centers[None]).sum(axis=2).argmin(axis=1)
        confusion = np.zeros((3, 3), dtype=int)
        np.add.at(confusion, (y_test, pred), 1)
        f1 = 2 * confusion.diagonal() / (confusion.sum(axis=0) + confusion.sum(axis=1))
        spectrum.append({'fold': fold, 'accuracy': float(confusion.trace()/confusion.sum()),
                         'macro_f1': float(f1.mean()), 'confusion': confusion.tolist()})
    (OUT / 'spectrum.json').write_text(json.dumps(spectrum, indent=2))
    print(spectrum)


if __name__ == '__main__':
    main()
