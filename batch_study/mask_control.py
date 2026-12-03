"""Paired exploratory comparison of recording composition and batch attention."""
import copy
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import CoWS
import Transfer
import Configs.transfer as transfer_config
from Model import ResNet1D
from Preparedata.Augmentation import random_waveform_transform, random_spectrogram_transform


class Waves(Dataset):
    def __init__(self, waves):
        self.waves = waves

    def __len__(self):
        return len(self.waves)

    def __getitem__(self, index):
        x = torch.from_numpy(self.waves[index][None]).float()
        wave = random_waveform_transform(x)
        spec = random_spectrogram_transform(x)
        return wave, torch.cat((spec, spec, spec), 0)


class MaskedAttention(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.encoder = original.encoder
        self.mask = None

    def forward(self, x):
        return self.encoder(x, mask=self.mask)


def attention_mask(batch, rows, mode, seed, device):
    records = [rows[i]['recording_id'] for i in batch]
    size = len(batch)
    same = np.equal.outer(records, records)
    np.fill_diagonal(same, False)
    if mode == 'original':
        mask = np.zeros((size, size), dtype=bool)
    elif mode == 'individual':
        mask = ~np.eye(size, dtype=bool)
    elif mode == 'record':
        mask = same
    elif mode == 'random':
        rng = np.random.default_rng(seed)
        mask = np.zeros((size, size), dtype=bool)
        for i in range(size):
            candidates = np.delete(np.arange(size), i)
            mask[i, rng.choice(candidates, size=int(same[i].sum()), replace=False)] = True
        assert np.array_equal(mask.sum(axis=1), same.sum(axis=1))
    else:
        raise ValueError(mode)
    assert not np.diag(mask).any()
    return torch.tensor(mask, device=device)


def make_batches(rows, mode, seed):
    groups = {}
    for row in rows:
        groups.setdefault((row['bearing_id'], row['recording_id']), []).append(int(row['window_id']))
    randomizer = np.random.default_rng(seed)
    shuffled = {key: randomizer.permutation(ids).tolist() for key, ids in groups.items()}
    bearings = sorted(set(k[0] for k in groups))
    records = {b: sorted(k for k in groups if k[0] == b) for b in bearings}
    assert len(bearings) == 3 and all(len(records[b]) == 2 for b in bearings)
    if mode == 'random':
        ids = randomizer.permutation(len(rows)).tolist()
        return [ids[i:i + 24] for i in range(0, len(ids), 24)]
    batches = []
    for step in range(4):
        batch = []
        for bearing in bearings:
            a, b = records[bearing]
            if mode == 'concentrated':
                key = (a, a, b, b)[step]
                start = (step % 2) * 8
                batch.extend(shuffled[key][start:start + 8])
            else:
                start = step * 4
                batch.extend(shuffled[a][start:start + 4])
                batch.extend(shuffled[b][start:start + 4])
        randomizer.shuffle(batch)
        batches.append(batch)
    assert sorted(i for batch in batches for i in batch) == list(range(len(rows)))
    return batches


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--output-dir', default='results_mask_control')
    opts = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    waves = np.load(ROOT / 'expanded_data/windows.npy')
    with (ROOT / 'expanded_data/metadata.csv').open() as f:
        rows = list(csv.DictReader(f))
    dataset = Waves(waves)
    output = ROOT / opts.output_dir / 'results.json'
    output.parent.mkdir(exist_ok=False)
    results = []
    for seed in opts.seeds:
        for mode in ('mixed',):
            for attention in ('original', 'individual', 'record', 'random'):
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                model = CoWS.Model(dim=256).to(device)
                model.projection_wave = MaskedAttention(model.projection_wave).to(device)
                model.projection_spec = MaskedAttention(model.projection_spec).to(device)
                opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, opts.epochs)
                losses = []
                for epoch in range(opts.epochs):
                    random.seed(seed * 1000 + epoch); np.random.seed(seed * 1000 + epoch); torch.manual_seed(seed * 1000 + epoch)
                    batches = make_batches(rows, mode, seed * 1000 + epoch)
                    loader = DataLoader(dataset, batch_sampler=batches, num_workers=0)
                    model.train()
                    batch_losses = []
                    for step, (wave, spec) in enumerate(loader):
                        mask = attention_mask(batches[step], rows, attention, seed * 100000 + epoch * 10 + step, device)
                        model.projection_wave.mask = mask
                        model.projection_spec.mask = mask
                        loss = model(wave.to(device), spec.to(device))
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                        batch_losses.append(loss.item())
                    losses.append(float(np.mean(batch_losses)))
                    scheduler.step()
                trained = copy.deepcopy(model.backbone_wave.state_dict())
                torch.save(trained, output.parent / f'wave_{seed}_{mode}_{attention}.pth')
                del model, opt, scheduler
                random.seed(seed + 10000); np.random.seed(seed + 10000); torch.manual_seed(seed + 10000)
                sys.argv = ['Transfer.py', '--num_workers', '0', '--tgt_data', 'HUSTBearing', '--tgt_load', '3']
                args = transfer_config.parse_args()
                train, val, test = Transfer.loadtgtdata(args)
                classifier = ResNet1D.resnet50_1D(num_classes=5).to(device)
                missing, unexpected = classifier.load_state_dict(trained, strict=False)
                assert set(missing) == {'fc.weight', 'fc.bias'} and not unexpected
                classifier.fc.weight.data.normal_(mean=0.0, std=0.1)
                classifier.fc.bias.data.zero_()
                head, backbone = [], []
                for name, param in classifier.named_parameters():
                    (head if name in {'fc.weight', 'fc.bias'} else backbone).append(param)
                optimizer = torch.optim.SGD([{'params': head, 'lr': args.classifier_lr},
                                              {'params': backbone, 'lr': args.backbone_lr}],
                                             0, momentum=0.9, weight_decay=5e-4)
                lr_schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.max_epochs)
                criterion = nn.CrossEntropyLoss()
                best, state, chosen = -1, None, None
                for epoch in range(args.max_epochs):
                    Transfer.train(classifier, train, optimizer, criterion, device)
                    score, _ = Transfer.evaluate(classifier, val, criterion, device)
                    lr_schedule.step()
                    if score >= best:
                        best, chosen, state = score, epoch + 1, copy.deepcopy(classifier.state_dict())
                classifier.load_state_dict(state)
                classifier.eval()
                matrix = np.zeros((5, 5), dtype=int)
                with torch.no_grad():
                    for x, y in test:
                        pred = classifier(x.to(device)).argmax(1).cpu().numpy()
                        np.add.at(matrix, (y.long().numpy(), pred), 1)
                recall = matrix.diagonal() / matrix.sum(axis=1)
                entry = {'seed': seed, 'mode': mode, 'attention': attention,
                         'pretrain_epochs': opts.epochs, 'pretrain_loss_final': losses[-1],
                         'best_epoch': chosen, 'validation_batch_mean': best,
                         'test_accuracy': float(matrix.trace() / matrix.sum()),
                         'recall': recall.tolist(), 'confusion': matrix.tolist()}
                results.append(entry)
                output.write_text(json.dumps({'device': str(device), 'results': results}, indent=2))
                print(json.dumps(entry), flush=True)


if __name__ == '__main__':
    main()
