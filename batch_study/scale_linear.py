"""Frozen-encoder linear probes for the four paired mask experiments."""
import copy
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import Transfer
import Configs.transfer as config
from Model import ResNet1D


def features(model, loader, device):
    xs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            xs.append(model(x.to(device)).cpu())
            ys.append(y.long().cpu())
    return torch.cat(xs), torch.cat(ys)


def main():
    torch.set_num_threads(4)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    output = ROOT / 'results_scale_linear'
    output.mkdir(exist_ok=False)
    results = []
    for target, load, labels, per_class in [('HUSTBearing', 3, '0,1,2,3,4', 10),
                                             ('HITBearing', 0, '0,1,2,3', 5)]:
        classes = len(labels.split(','))
        for run in range(6):
            epochs = (20, 60)[run // 3]
            seed = (1, 2, 3)[run % 3]
            for method in ('original', 'individual', 'mlp'):
                run_seed = seed + 10000
                random.seed(run_seed); np.random.seed(run_seed); torch.manual_seed(run_seed)
                sys.argv = ['Transfer.py', '--num_workers', '0', '--tgt_data', target,
                            '--tgt_load', str(load), '--labels', labels, '--num_train', str(per_class)]
                args = config.parse_args()
                loaders = Transfer.loadtgtdata(args)
                model = ResNet1D.resnet50_1D(num_classes=classes).to(device)
                path = ROOT / 'results_scale_pretrain' / f'wave_{epochs}_{seed}_{method}.pth'
                state = torch.load(path, map_location='cpu', weights_only=True)
                missing, unexpected = model.load_state_dict(state, strict=False)
                assert set(missing) == {'fc.weight', 'fc.bias'} and not unexpected
                model.fc = nn.Identity()
                model.eval()
                assert not model.training and all(not m.training for m in model.modules())
                (train_x, train_y), (val_x, val_y), (test_x, test_y) = [features(model, loader, device) for loader in loaders]
                del model
                assert len(train_y) == classes * per_class and len(val_y) == classes * 100 and len(test_y) == classes * 100
                torch.manual_seed(run_seed)
                head = nn.Linear(train_x.shape[1], classes)
                head.weight.data.normal_(mean=0.0, std=0.1); head.bias.data.zero_()
                opt = torch.optim.SGD(head.parameters(), lr=args.classifier_lr, momentum=0.9, weight_decay=5e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.max_epochs)
                best, best_epoch, best_state = -1, 0, None
                for epoch in range(args.max_epochs):
                    opt.zero_grad()
                    loss = nn.functional.cross_entropy(head(train_x), train_y)
                    loss.backward(); opt.step(); sched.step()
                    with torch.no_grad():
                        preds = head(val_x).argmax(1)
                        batch_scores = [(preds[i:i+args.batch_size] == val_y[i:i+args.batch_size]).float().mean().item() for i in range(0, len(val_y), args.batch_size)]
                        score = float(np.mean(batch_scores))
                    if score >= best:
                        best, best_epoch, best_state = score, epoch + 1, copy.deepcopy(head.state_dict())
                head.load_state_dict(best_state)
                with torch.no_grad():
                    prediction = head(test_x).argmax(1).numpy()
                matrix = np.zeros((classes, classes), dtype=int)
                np.add.at(matrix, (test_y.numpy(), prediction), 1)
                entry = {'target': target, 'epochs': epochs, 'seed': seed, 'method': method, 'accuracy': float(matrix.trace()/matrix.sum()),
                         'best_epoch': best_epoch, 'val_batch_mean': best, 'confusion': matrix.tolist(),
                         'checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                results.append(entry)
                (output / 'results.json').write_text(json.dumps({'device': str(device), 'results': results}, indent=2))
                print(json.dumps(entry), flush=True)


if __name__ == '__main__':
    main()
