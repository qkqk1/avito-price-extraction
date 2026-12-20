import argparse
from pathlib import Path

import pandas as pd

from price_extraction.pipeline import read_csv, run, write_answer


def main():
    ap = argparse.ArgumentParser(description='Train on train.csv + val.csv and write answer.csv for test.csv')
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default='answer.csv')
    ap.add_argument('--seeds', default='0,1,2')
    args = ap.parse_args()

    data = Path(args.data)
    train = pd.concat([read_csv(data / 'train.csv'), read_csv(data / 'val.csv')], ignore_index=True)
    test = read_csv(data / 'test.csv')
    pred, thr, oof = run(train, test, [int(s) for s in args.seeds.split(',')])
    write_answer(pred, list(test.chat_id), args.out)

    ans = read_csv(args.out)
    assert list(ans.columns) == ['chat_id', 'target_price']
    assert len(ans) == len(test) and ans.chat_id.is_unique and set(ans.chat_id) == set(test.chat_id)
    assert (ans.target_price != '').all()
    print('thresholds:', thr)
    print('CV macro-F1 on train+val:', {k: round(v, 4) for k, v in oof.items()})
    print(f'saved {args.out}: {len(ans)} rows, prices in {(ans.target_price != "NONE").mean():.1%}')


if __name__ == '__main__':
    main()
