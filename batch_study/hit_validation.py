"""Evaluate saved pilot encoders and controls on the held-out XJTU task."""
import copy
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
import Configs.transfer as transfer_config
from Model import ResNet1D


def main():
    torch.set_num_threads(4)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    output = ROOT / 'results_hit'
    output.mkdir(exist_ok=True)
    results = []
    for seed in (1, 2, 3, 4, 5):
        for mode, attention in [('concentrated', 'batch'), ('mixed', 'batch'),
                                ('concentrated', 'individual'), ('mixed', 'individual'),
                                ('random', 'batch'), ('random', 'individual'),
                                ('random_initialization', 'control'), ('author_weight', 'control')]:
            init_seed = seed + 10000
            random.seed(init_seed)
            np.random.seed(init_seed)
            torch.manual_seed(init_seed)
            sys.argv = ['Transfer.py', '--num_workers', '0', '--tgt_data', 'HITBearing',
                        '--tgt_load', '0', '--labels', '0,1,2,3', '--num_train', '5']
            args = transfer_config.parse_args()
            train, val, test = Transfer.loadtgtdata(args)
            model = ResNet1D.resnet50_1D(num_classes=4).to(device)
            if mode != 'random_initialization':
                path = (ROOT.parent / 'Checkpoint/CoWS_Bearing_load0.pth' if mode == 'author_weight'
                        else ROOT / ('results_expanded' if seed in (1, 2) else 'results_expanded_more') / f'wave_{seed}_{mode}_{attention}.pth')
                state = torch.load(path, map_location='cpu', weights_only=True)
                missing, unexpected = model.load_state_dict(state, strict=False)
                assert set(missing) == {'fc.weight', 'fc.bias'} and not unexpected
            model.fc.weight.data.normal_(mean=0.0, std=0.1)
            model.fc.bias.data.zero_()
            head, backbone = [], []
            for name, parameter in model.named_parameters():
                (head if name in {'fc.weight', 'fc.bias'} else backbone).append(parameter)
            optimizer = torch.optim.SGD([{'params': head, 'lr': args.classifier_lr},
                                         {'params': backbone, 'lr': args.backbone_lr}],
                                        0, momentum=0.9, weight_decay=5e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.max_epochs)
            criterion = nn.CrossEntropyLoss()
            best, best_epoch, state = -1, None, None
            for epoch in range(args.max_epochs):
                Transfer.train(model, train, optimizer, criterion, device)
                val_acc, _ = Transfer.evaluate(model, val, criterion, device)
                scheduler.step()
                if val_acc >= best:
                    best, best_epoch, state = val_acc, epoch + 1, copy.deepcopy(model.state_dict())
            model.load_state_dict(state)
            model.eval()
            confusion = np.zeros((4, 4), dtype=int)
            with torch.no_grad():
                for x, y in test:
                    pred = model(x.to(device)).argmax(1).cpu().numpy()
                    np.add.at(confusion, (y.long().numpy(), pred), 1)
            denom = confusion.sum(axis=0) + confusion.sum(axis=1)
            f1 = np.divide(2 * confusion.diagonal(), denom, out=np.zeros(4), where=denom != 0)
            entry = {'seed': seed, 'mode': mode, 'attention': attention,
                     'target': 'HITBearing/load0', 'train_per_class': 5,
                     'best_epoch': best_epoch, 'validation_batch_mean_pct': best,
                     'accuracy': float(confusion.trace() / confusion.sum()),
                     'macro_f1': float(f1.mean()), 'confusion': confusion.tolist()}
            results.append(entry)
            (output / 'hit.json').write_text(json.dumps({'device': str(device), 'results': results}, indent=2))
            print(json.dumps(entry), flush=True)


if __name__ == '__main__':
    main()
