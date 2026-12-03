"""Exploratory paired pretraining on 13 PU bearings with two training budgets."""
import copy
import json
import pickle
import random
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import CoWS
from mask_control import Waves, MaskedAttention


def main():
    torch.set_num_threads(4)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    with (ROOT.parent / 'Data/Bearing/load0.pkl').open('rb') as f:
        data = pickle.load(f)
    assert sorted(data) == list(range(13)) and all(len(data[k]) >= 16 for k in data)
    source_ids = [k for k in range(13) if k not in (2, 9)]
    assert len(source_ids) == 11
    dataset = Waves(np.concatenate([data[k][:16] for k in source_ids]))
    output = ROOT / 'results_independent_bearing_pretrain'
    output.mkdir(exist_ok=False)
    results = []
    for epochs in (60,):
        for seed in (1, 2, 3):
            for method in ('original', 'individual'):
                for lr in (0.03, 0.1, 0.2):
                    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                    model = CoWS.Model(dim=256).to(device)
                    if method == 'mlp':
                        model.projection_wave = nn.Sequential(nn.Linear(512, 3850), nn.GELU(), nn.Dropout(.5), nn.Linear(3850, 512)).to(device)
                        model.projection_spec = nn.Sequential(nn.Linear(512, 3850), nn.GELU(), nn.Dropout(.5), nn.Linear(3850, 512)).to(device)
                    else:
                        model.projection_wave = MaskedAttention(model.projection_wave).to(device)
                        model.projection_spec = MaskedAttention(model.projection_spec).to(device)
                    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=.9, weight_decay=5e-4)
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
                    for epoch in range(epochs):
                        random.seed(seed*1000+epoch); np.random.seed(seed*1000+epoch); torch.manual_seed(seed*1000+epoch)
                        rng = np.random.default_rng(seed*1000+epoch)
                        indices = [rng.permutation(np.arange(k*16, (k+1)*16)) for k in range(11)]
                        batches = []
                        for step in range(8):
                            batch = [int(i) for bearing in indices for i in bearing[step*2:step*2+2]]
                            rng.shuffle(batch); batches.append(batch)
                        assert sorted(i for batch in batches for i in batch) == list(range(176))
                        model.train(); batch_losses = []
                        for wave, spec in DataLoader(dataset, batch_sampler=batches, num_workers=0):
                            if method != 'mlp':
                                mask = (~torch.eye(len(wave), dtype=torch.bool, device=device)) if method == 'individual' else None
                                model.projection_wave.mask = mask; model.projection_spec.mask = mask
                            loss = model(wave.to(device), spec.to(device))
                            opt.zero_grad(); loss.backward(); opt.step(); batch_losses.append(loss.item())
                        scheduler.step()
                    path = output / f'wave_{epochs}_{seed}_{method}_lr{lr}.pth'
                    torch.save(copy.deepcopy(model.backbone_wave.state_dict()), path)
                    results.append({'epochs': epochs, 'seed': seed, 'method': method, 'lr': lr, 'final_loss': float(np.mean(batch_losses)), 'checkpoint': path.name})
                    (output / 'pretrain.json').write_text(json.dumps(results, indent=2))
                    print(json.dumps(results[-1]), flush=True)
                    del model, opt, scheduler

if __name__ == '__main__':
    main()
