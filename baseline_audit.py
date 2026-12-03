"""Repeat the author's HUST transfer protocol and save auditable metrics."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

import Transfer
import Configs.transfer as config
from Model import ResNet1D


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 1, 2, 3, 4])
    parser.add_argument('--output', default='audit_results/baseline_hust_wc4.json')
    options = parser.parse_args()
    output = Path(options.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    torch.set_num_threads(4)
    results = []
    for seed in options.seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        import sys
        sys.argv = ['Transfer.py', '--tgt_data', 'HUSTBearing', '--tgt_load', '3', '--num_workers', '0']
        args = config.parse_args()
        train, val, test = Transfer.loadtgtdata(args)
        model = ResNet1D.resnet50_1D(num_classes=5).to(device)
        model = Transfer.load_checkpoint(model, './Checkpoint/CoWS_Bearing_load0.pth')
        head, backbone = [], []
        for name, parameter in model.named_parameters():
            (head if name in {'fc.weight', 'fc.bias'} else backbone).append(parameter)
        optimizer = torch.optim.SGD([{'params': head, 'lr': args.classifier_lr},
                                     {'params': backbone, 'lr': args.backbone_lr}],
                                    0, momentum=0.9, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.max_epochs)
        criterion = nn.CrossEntropyLoss()
        best, best_epoch = -1, None
        for epoch in range(args.max_epochs):
            Transfer.train(model, train, optimizer, criterion, device)
            val_acc, _ = Transfer.evaluate(model, val, criterion, device)
            scheduler.step()
            if val_acc >= best:
                best, best_epoch = val_acc, epoch + 1
                model.eval()
                predictions, labels, batch_scores = [], [], []
                with torch.no_grad():
                    for x, y in test:
                        predicted = model(x.to(device)).argmax(1).cpu()
                        labels.extend(y.long().tolist())
                        predictions.extend(predicted.tolist())
                        batch_scores.append(float((predicted == y.long()).float().mean().item() * 100))
        labels, predictions = np.array(labels), np.array(predictions)
        matrix = np.zeros((5, 5), dtype=int)
        np.add.at(matrix, (labels, predictions), 1)
        result = {'seed': seed, 'best_epoch': best_epoch, 'validation_author_pct': best,
                  'test_author_pct': float(np.mean(batch_scores)),
                  'test_sample_pct': float(np.mean(labels == predictions) * 100),
                  'recall_by_class_pct': (matrix.diagonal() / matrix.sum(axis=1) * 100).tolist(),
                  'confusion_matrix': matrix.tolist()}
        results.append(result)
        output.write_text(json.dumps({'device': str(device), 'torch': torch.__version__,
                                     'results': results}, indent=2), encoding='utf-8')
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
