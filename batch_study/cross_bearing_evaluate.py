"""Compare frozen and fully fine-tuned CoWS on reciprocal bearing splits."""
import copy
import itertools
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
from Model import ResNet1D
from linear_probe import features


def load_split(fold, role):
    with np.load(ROOT / 'cross_bearing_data' / str(fold) / f'{role}.npz') as split:
        return TensorDataset(torch.from_numpy(split['waves'][:, None, :]), torch.from_numpy(split['labels']).long())


def confusion(model, loader, device):
    matrix = np.zeros((3, 3), dtype=int)
    model.eval()
    with torch.no_grad():
        for waves, labels in loader:
            np.add.at(matrix, (labels.numpy(), model(waves.to(device)).argmax(1).cpu().numpy()), 1)
    return matrix


def fit(datasets, checkpoint, seed, frozen, device):
    run_seed = seed + 10000
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    model = ResNet1D.resnet50_1D(num_classes=3).to(device)
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    missing, unexpected = model.load_state_dict(weights, strict=False)
    assert set(missing) == {'fc.weight', 'fc.bias'} and not unexpected
    if frozen:
        head = model.fc
        model.fc = nn.Identity()
        model.eval()
        datasets = [TensorDataset(*features(model, DataLoader(split, batch_size=256), device))
                    for split in datasets]
        model = head
        classifier = head
        parameters = [{'params': head.parameters(), 'lr': .01}]
    else:
        classifier = model.fc
        parameters = [{'params': classifier.parameters(), 'lr': .01},
                      {'params': [p for name,p in model.named_parameters() if not name.startswith('fc.')], 'lr': .001}]
    with torch.no_grad():
        classifier.weight.normal_(0, .1)
        classifier.bias.zero_()
    train, valid, test = [DataLoader(split, batch_size=256, shuffle=(i == 0))
                          for i, split in enumerate(datasets)]
    optimizer = torch.optim.SGD(parameters, momentum=.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 40)
    best = -1
    for _ in range(40):
        model.train()
        for x, y in train:
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x.to(device)), y.to(device)).backward()
            optimizer.step()
        scheduler.step()
        score = confusion(model, valid, device).trace()
        if score >= best:
            best = score
            state = copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model, test


def run(datasets, checkpoint, seed, frozen, device):
    model, test = fit(datasets, checkpoint, seed, frozen, device)
    matrix = confusion(model, test, device)
    assert matrix.sum() == len(datasets[2])
    f1 = 2 * matrix.diagonal() / (matrix.sum(axis=0) + matrix.sum(axis=1))
    return {'accuracy': float(matrix.trace()/matrix.sum()), 'macro_f1': float(f1.mean()),
            'confusion': matrix.tolist()}


def main():
    torch.set_num_threads(4)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    output = ROOT / 'results_cross_bearing'
    output.mkdir()
    results = []
    for fold in (0, 1):
        datasets = [load_split(fold, role) for role in ('train', 'validation', 'test')]
        for method, seed, frozen in itertools.product(('original', 'individual'), (1, 2, 3), (True, False)):
            path = ROOT / 'results_cross_bearing_pretrain' / f'wave_60_{seed}_{method}_lr0.03.pth'
            scores = run(datasets, path, seed, frozen, device)
            entry = {'fold': fold, 'method': method, 'seed': seed, 'frozen': frozen, **scores}
            results.append(entry)
            (output / 'results.json').write_text(json.dumps(results, indent=2))
            print(json.dumps(entry), flush=True)


if __name__ == '__main__':
    main()
