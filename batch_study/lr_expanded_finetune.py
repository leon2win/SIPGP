"""Paired full finetuning of 13-bearing pretraining checkpoints."""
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
import Configs.transfer as config
from Model import ResNet1D


def main():
    torch.set_num_threads(4)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    out = ROOT / 'results_lr_expanded_finetune'
    out.mkdir(exist_ok=False)
    results = []
    for target, load, labels, ntrain in [('HUSTBearing', 3, '0,1,2,3,4', 10), ('HITBearing', 0, '0,1,2,3', 5)]:
        classes = len(labels.split(','))
        for epochs in (60,):
            for seed in (1, 2, 3, 4, 5):
                for method in ('original', 'individual'):
                    for lr in (0.03, 0.1, 0.2):
                        if seed <= 3 and (target == 'HITBearing' or lr == 0.1):
                            continue
                        run_seed = seed + 10000
                        random.seed(run_seed); np.random.seed(run_seed); torch.manual_seed(run_seed)
                        sys.argv = ['Transfer.py', '--num_workers', '0', '--tgt_data', target, '--tgt_load', str(load), '--labels', labels, '--num_train', str(ntrain)]
                        args = config.parse_args()
                        train, val, test = Transfer.loadtgtdata(args)
                        model = ResNet1D.resnet50_1D(num_classes=classes).to(device)
                        checkpoint_dir = 'results_lr_expanded_pretrain' if seed >= 4 else 'results_lr_pretrain'
                        path = ROOT / checkpoint_dir / f'wave_{epochs}_{seed}_{method}_lr{lr}.pth'
                        missing, unexpected = model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=False)
                        assert set(missing) == {'fc.weight', 'fc.bias'} and not unexpected
                        model.fc.weight.data.normal_(mean=0., std=.1); model.fc.bias.data.zero_()
                        head, backbone = [], []
                        for name, p in model.named_parameters():
                            (head if name in {'fc.weight', 'fc.bias'} else backbone).append(p)
                        opt = torch.optim.SGD([{'params': head, 'lr': args.classifier_lr}, {'params': backbone, 'lr': args.backbone_lr}], 0, momentum=.9, weight_decay=5e-4)
                        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.max_epochs)
                        criterion = nn.CrossEntropyLoss()
                        best, state, chosen = -1, None, None
                        for epoch in range(args.max_epochs):
                            Transfer.train(model, train, opt, criterion, device)
                            score, _ = Transfer.evaluate(model, val, criterion, device)
                            schedule.step()
                            if score >= best:
                                best, chosen, state = score, epoch + 1, copy.deepcopy(model.state_dict())
                        model.load_state_dict(state); model.eval()
                        matrix = np.zeros((classes, classes), dtype=int)
                        with torch.no_grad():
                            for x, y in test:
                                pred = model(x.to(device)).argmax(1).cpu().numpy()
                                np.add.at(matrix, (y.long().numpy(), pred), 1)
                        assert matrix.sum() == classes*100
                        entry = {'target': target, 'epochs': epochs, 'seed': seed, 'method': method, 'pretrain_lr': lr, 'accuracy': float(matrix.trace()/matrix.sum()), 'best_epoch': chosen, 'val_batch_mean': best, 'confusion': matrix.tolist()}
                        results.append(entry)
                        (out / 'results.json').write_text(json.dumps({'device': str(device), 'results': results}, indent=2))
                        print(json.dumps(entry), flush=True)

if __name__ == '__main__':
    main()
