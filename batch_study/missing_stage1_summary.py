"""Validate the saved test grid and summarize paired block penalties."""
import itertools
import json
import statistics

from missing_stage1 import MASK_SEEDS, MODEL_SEEDS, MODES, RATES, RESULTS, metrics, np

rows = json.loads((RESULTS / 'results.json').read_text())
index = {(r['fold'], r['method'], r['model_seed'], r['mode'], r['nominal_pct'], r['mask_seed']): r for r in rows}
assert len(rows) == len(index) == 248
summary = []
for fold in (0, 1):
    n = 900 if fold == 0 else 600
    with np.load(RESULTS / f'fold_{fold}_masks.npz') as masks:
        assert len(masks.files) == 31 and not masks['clean'].any()
        for mode, rate, seed in itertools.product(MODES, RATES, MASK_SEEDS):
            mask = masks[f'{mode}_{rate}_{seed}']
            assert mask.shape == (n, 1024) and mask.dtype == np.bool_
            assert (mask.sum(axis=1) == round(rate * 1024 / 100)).all()
            if mode == 'contiguous_block':
                padded = np.pad(mask.astype(np.int8), ((0, 0), (1, 1)))
                assert ((np.diff(padded, axis=1) == 1).sum(axis=1) == 1).all()
    for method, seeds in (('cows', MODEL_SEEDS), ('frequency', (None,))):
        def query(model_seed, mode, rate, mask_seed):
            entry = index[fold, method, model_seed, mode, rate, mask_seed]
            matrix = np.asarray(entry['confusion'])
            assert (matrix.sum(axis=1) == n // 3).all()
            assert metrics(matrix)['macro_f1'] == entry['macro_f1']
            return entry

        clean = [query(s, 'clean', 0, None)['macro_f1'] for s in seeds]
        clean_mean = statistics.mean(clean)
        for rate in RATES:
            point = [query(s, MODES[0], rate, k) for s,k in itertools.product(seeds, MASK_SEEDS)]
            block = [query(s, MODES[1], rate, k) for s,k in itertools.product(seeds, MASK_SEEDS)]
            point_mean = statistics.mean(row['macro_f1'] for row in point)
            block_mean = statistics.mean(row['macro_f1'] for row in block)
            differences = [100 * (b['macro_f1'] - a['macro_f1']) for a,b in zip(point,block)]
            entry = {'fold': fold, 'method': method, 'rate_pct': rate, 'clean_f1': clean_mean,
                     'point_f1': point_mean, 'block_f1': block_mean,
                     'block_minus_point_pp': statistics.mean(differences),
                     'block_worse_count': sum(d < 0 for d in differences), 'pairs': len(differences),
                     'point_recall': np.mean([r['recall'] for r in point], axis=0).tolist(),
                     'block_recall': np.mean([r['recall'] for r in block], axis=0).tolist()}
            summary.append(entry)
            print(fold, method, rate, 'f1', np.round(100*np.asarray([clean_mean,point_mean,block_mean]),2).tolist(),
                  'block minus point pp', round(entry['block_minus_point_pp'],2),
                  f"block worse {entry['block_worse_count']}/{len(differences)}")
meets = [rate for rate in RATES if all(r['block_minus_point_pp'] <= -3 for r in summary
                                     if r['method'] == 'cows' and r['rate_pct'] == rate)]
(RESULTS / 'summary.json').write_text(json.dumps({'rates_meeting_block_penalty_both_folds': meets,
    'pilot_threshold_met': len(meets) >= 2, 'results': summary}, indent=2))
