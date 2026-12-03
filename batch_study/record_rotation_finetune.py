"""Repeat the PU evaluation with two rotations of complete recordings."""
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import Transfer
from Model import ResNet1D


def main(rotation):
    torch.set_num_threads(4)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    out = ROOT / f'results_record_rotation_{rotation}'
    out.mkdir(exist_ok=False)
    sets = []
    for split in ('train', 'validation', 'test'):
        d = np.load(ROOT/'record_rotation_data'/str(rotation)/f'{split}.npz')
        sets.append(TensorDataset(torch.from_numpy(d['waves'][:, None, :]).float(), torch.from_numpy(d['labels']).long()))
    assert [len(x) for x in sets] == [15,300,300]
    results = []
    for seed in (1,2,3):
        for method, rates in (('original', (.03,.1,.2)), ('individual', (.03,.1,.2)), ('random_init', (None,))):
            for lr in rates:
                run_seed = seed + 10000
                random.seed(run_seed); np.random.seed(run_seed); torch.manual_seed(run_seed)
                train = DataLoader(sets[0], batch_size=256, shuffle=True, num_workers=0)
                val = DataLoader(sets[1], batch_size=256, shuffle=False, num_workers=0)
                test = DataLoader(sets[2], batch_size=256, shuffle=False, num_workers=0)
                model = ResNet1D.resnet50_1D(num_classes=3).to(device)
                if method != 'random_init':
                    path = ROOT/'results_independent_bearing_pretrain'/f'wave_60_{seed}_{method}_lr{lr}.pth'
                    missing, unexpected = model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=False)
                    assert set(missing) == {'fc.weight', 'fc.bias'} and not unexpected
                model.fc.weight.data.normal_(mean=0., std=.1); model.fc.bias.data.zero_()
                head, backbone = [], []
                for name, parameter in model.named_parameters():
                    (head if name in {'fc.weight', 'fc.bias'} else backbone).append(parameter)
                opt = torch.optim.SGD([{'params': head, 'lr': .01}, {'params': backbone, 'lr': .001}], 0, momentum=.9, weight_decay=5e-4)
                schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 40)
                criterion = nn.CrossEntropyLoss()
                best, state, chosen = -1., None, None
                for epoch in range(40):
                    Transfer.train(model, train, opt, criterion, device)
                    score, _ = Transfer.evaluate(model, val, criterion, device)
                    schedule.step()
                    if score >= best:
                        best, chosen, state = score, epoch+1, copy.deepcopy(model.state_dict())
                model.load_state_dict(state); model.eval()
                matrix = np.zeros((3,3), dtype=int)
                with torch.no_grad():
                    for x,y in test:
                        pred = model(x.to(device)).argmax(1).cpu().numpy()
                        np.add.at(matrix,(y.numpy(),pred),1)
                assert matrix.sum()==300 and (matrix.sum(axis=1)==100).all()
                denom = matrix.sum(axis=0) + matrix.sum(axis=1)
                f1 = np.divide(2*matrix.diagonal(), denom, out=np.zeros(3), where=denom != 0).mean()
                result = {'seed':seed, 'method':method, 'pretrain_lr':lr, 'accuracy':float(matrix.trace()/300),
                          'macro_f1':float(f1), 'best_epoch':chosen, 'validation_batch_mean_pct':best,
                          'confusion':matrix.tolist()}
                results.append(result)
                (out/'results.json').write_text(json.dumps({'device':str(device),'rotation':rotation,'results':results},indent=2))
                print(json.dumps(result),flush=True)

if __name__ == '__main__':
    for rotation in (1, 2):
        main(rotation)
