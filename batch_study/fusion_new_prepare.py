"""Verify and window nine predetermined recordings from three new PU bearings."""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
RECORDS = {'K003': (18, 17, 7), 'KA04': (10, 13, 12), 'KI04': (13, 20, 3)}


def prepare(records_by_bearing, raw_folder, output):
    windows, labels, manifest = [], [], []
    for label, (bearing, records) in enumerate(records_by_bearing.items()):
        archive = raw_folder / f'{bearing}.rar'
        for record in records:
            stem = f'N15_M07_F10_{bearing}_{record}'
            member = f'{bearing}/{stem}.mat'
            command = subprocess.run(['bsdtar', '-xOf', str(archive), member],
                                     capture_output=True, check=False)
            # The archive may be a prefix. Verify it contains a complete, parseable MAT member.
            from io import BytesIO
            payload = command.stdout
            channel = loadmat(BytesIO(payload), simplify_cells=True)[stem]['Y']
            signal = np.asarray(next(c['Data'] for c in channel if c['Name'] == 'vibration_1'))
            data = signal.reshape(-1)[:102400].astype(np.float32).reshape(100, 1024)
            span = np.ptp(data, axis=1, keepdims=True)
            assert np.isfinite(signal).all() and (span > 0).all()
            windows.append((data - data.min(axis=1, keepdims=True)) / span)
            labels.extend([label] * len(data))
            manifest.append({'bearing': bearing, 'label': label, 'record': member,
                             'sha256': hashlib.sha256(payload).hexdigest(), 'windows': len(data)})
    assert len({r['sha256'] for r in manifest}) == 9
    output.mkdir()
    np.savez(output / 'test.npz', waves=np.concatenate(windows), labels=np.array(labels))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    prepare(RECORDS, ROOT / 'fusion_new_raw', ROOT / 'fusion_new_data')
