"""Repeat paired pretraining and log deterministic evaluation-mode diagnostics."""
import copy
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import CoWS
from mask_control import Waves, MaskedAttention


def feature_stats(features):
    array = features.detach().float().cpu().numpy().astype(np.float64)
    centered = array - array.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    energy = singular ** 2
    if energy.sum() < 1e-20:
        effective_rank = 0.0
    else:
        p = energy / energy.sum()
        p = p[p > 0]
        effective_rank = float(np.exp(-(p * np.log(p)).sum()))
    return {'mean_feature_std': float(centered.std(axis=0).mean()), 'effective_rank': effective_rank}


def diagnose(model, diagnostic_wave, diagnostic_spec, method, device):
    model.eval()
    with torch.no_grad():
        wave_features = model.backbone_wave(diagnostic_wave.to(device))
        spec_features = model.backbone_spec(diagnostic_spec.to(device))
        mask = ~torch.eye(len(diagnostic_wave), dtype=torch.bool, device=device) if method == 'individual' else None
        model.projection_wave.mask = mask
        model.projection_spec.mask = mask
        wave_projection = model.projection_wave(wave_features)
        spec_projection = model.projection_spec(spec_features)
        logits = model._cosin_sim(wave_projection, spec_projection)
        labels = torch.arange(len(diagnostic_wave), device=device)
        accuracy = ((logits.argmax(1) == labels).float().mean() + (logits.argmax(0) == labels).float().mean()) / 2
        return {'match_accuracy': float(accuracy.cpu()), 'eval_loss': float(model._criterion(logits).cpu()),
                'temperature_exp': float(model.temperature.exp().cpu()),
                'wave_encoder': feature_stats(wave_features), 'spec_encoder': feature_stats(spec_features),
                'wave_projection': feature_stats(wave_projection), 'spec_projection': feature_stats(spec_projection)}


def main():
    torch.set_num_threads(4)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    with (ROOT.parent / 'Data/Bearing/load0.pkl').open('rb') as f:
        data = pickle.load(f)
    dataset = Waves(np.concatenate([data[k][:16] for k in range(13)]))
    # Fixed evaluation inputs, including fixed augmentation, shared across all runs.
    random.seed(901); np.random.seed(901); torch.manual_seed(901)
    diagnostic_ids = [k * 16 + i for k in range(13) for i in (0, 1)]
    diagnostic_wave, diagnostic_spec = next(iter(DataLoader(dataset, batch_sampler=[diagnostic_ids], num_workers=0)))
    output = ROOT / 'results_pretrain_diagnostics'
    output.mkdir(exist_ok=False)
    summary = []
    for seed in (1, 2, 3):
        for method in ('original', 'individual'):
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            model = CoWS.Model(dim=256).to(device)
            model.projection_wave = MaskedAttention(model.projection_wave).to(device)
            model.projection_spec = MaskedAttention(model.projection_spec).to(device)
            opt = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9, weight_decay=5e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 60)
            history = []
            for epoch in range(60):
                random.seed(seed*1000+epoch); np.random.seed(seed*1000+epoch); torch.manual_seed(seed*1000+epoch)
                rng = np.random.default_rng(seed*1000+epoch)
                indices = [rng.permutation(np.arange(k*16, (k+1)*16)) for k in range(13)]
                batches = []
                for step in range(8):
                    batch = [int(i) for bearing in indices for i in bearing[step*2:step*2+2]]
                    rng.shuffle(batch); batches.append(batch)
                assert sorted(i for batch in batches for i in batch) == list(range(208))
                model.train(); losses = []
                for wave, spec in DataLoader(dataset, batch_sampler=batches, num_workers=0):
                    mask = ~torch.eye(len(wave), dtype=torch.bool, device=device) if method == 'individual' else None
                    model.projection_wave.mask = mask; model.projection_spec.mask = mask
                    loss = model(wave.to(device), spec.to(device))
                    opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
                scheduler.step()
                stats = diagnose(model, diagnostic_wave, diagnostic_spec, method, device)
                history.append({'epoch': epoch+1, 'train_loss': float(np.mean(losses)), **stats})
                (output / f'history_{seed}_{method}.json').write_text(json.dumps(history, indent=2))
            previous = torch.load(ROOT / 'results_scale_pretrain' / f'wave_60_{seed}_{method}.pth', map_location='cpu', weights_only=True)
            current = model.backbone_wave.state_dict()
            difference = max(float((current[k].detach().cpu().double() - previous[k].double()).abs().max()) for k in previous)
            torch.save(copy.deepcopy(current), output / f'wave_{seed}_{method}.pth')
            entry = {'seed': seed, 'method': method, 'max_checkpoint_abs_difference': difference, 'final': history[-1]}
            summary.append(entry)
            (output / 'summary.json').write_text(json.dumps({'device': str(device), 'runs': summary}, indent=2))
            print(json.dumps(entry), flush=True)
            del model, opt, scheduler

if __name__ == '__main__':
    main()
