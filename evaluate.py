import argparse
from pathlib import Path

from price_extraction.pipeline import read_csv, run
from price_extraction.ranker import metric


def main():
    ap = argparse.ArgumentParser(description='Train on train.csv only and score on val.csv (holdout check)')
    ap.add_argument('--data', default='data')
    ap.add_argument('--seeds', default='0,1,2')
    args = ap.parse_args()

    data = Path(args.data)
    train, val = read_csv(data / 'train.csv'), read_csv(data / 'val.csv')
    pred, thr, oof = run(train, val, [int(s) for s in args.seeds.split(',')])
    gold = dict(zip(val.chat_id, val.target))
    vert = dict(zip(val.chat_id, val.vertical))
    print('thresholds (from train OOF):', thr)
    print('CV macro-F1 on train:', {k: round(v, 4) for k, v in oof.items()})
    print('holdout macro-F1 on val:', {k: round(v, 4) for k, v in metric(gold, pred, vert).items()})


if __name__ == '__main__':
    main()
