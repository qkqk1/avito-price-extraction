import csv
from multiprocessing import Pool

import pandas as pd

from .features import dialog_cands
from .ranker import fit_predict, apply_thresholds
from .text_models import add_stack


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _dialog_rows(args):
    chat_id, vertical, payload, target = args
    rows = dialog_cands(payload, vertical)
    for r in rows:
        r['chat_id'] = chat_id
        r['y'] = int(target is not None and r['txt'] == target)
        r.pop('_v')
    return rows


def build_candidates(raw, n_jobs=2):
    targets = raw['target'] if 'target' in raw else [None] * len(raw)
    with Pool(n_jobs) as pool:
        res = pool.map(_dialog_rows, list(zip(raw.chat_id, raw.vertical, raw.payload, targets)), chunksize=200)
    return pd.DataFrame([r for rows in res for r in rows])


def run(train_raw, test_raw, seeds=(0, 1, 2)):
    train_c = build_candidates(train_raw)
    test_c = build_candidates(test_raw)
    train_c, (test_c,) = add_stack(train_c, train_raw, [(test_c, test_raw)])
    gold = dict(zip(train_raw.chat_id, train_raw.target))
    vert = dict(zip(train_raw.chat_id, train_raw.vertical))
    best, thr, oof_score = fit_predict(train_c, gold, vert, test_c, seeds)
    return apply_thresholds(best, thr, list(test_raw.chat_id)), thr, oof_score


def write_answer(pred, ids, path):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL, lineterminator='\n')
        w.writerow(['chat_id', 'target_price'])
        for cid in ids:
            w.writerow([cid, pred[cid]])
