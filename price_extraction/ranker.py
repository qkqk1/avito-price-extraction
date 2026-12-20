import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold, KFold

from .features import CAT

VERTS = ['Goods', 'Transport', 'Realty', 'Services']
DROP = ['txt', 'chat_id', 'y', 'start', 'end']

CLS_PARAMS = dict(objective='binary', learning_rate=0.03, num_leaves=31, min_data_in_leaf=20, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, cat_smooth=10, cat_l2=10, verbose=-1,
                  num_threads=2, seed=0)
RANK_PARAMS = dict(CLS_PARAMS, objective='lambdarank', metric='ndcg', lambdarank_truncation_level=3)
GATE_PARAMS = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_data_in_leaf=30, feature_fraction=0.8,
                   bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=2, seed=0)
CLS_ROUNDS, RANK_ROUNDS, GATE_ROUNDS = 900, 600, 500
TOP_COLS = ['bi_from_end', 'val', 'r_seller_max', 'm_offer', 'm_no', 'k_q_R', 'k_mogu_R', 'k_mogu_L', 'k_za_L',
            'is_last_cmsg']


class Encoder:
    def fit(self, df, min_count=15):
        self.maps = {}
        for c in CAT:
            vc = df[c].value_counts()
            self.maps[c] = {k: i + 1 for i, k in enumerate(vc[vc >= min_count].index)}
        return self

    def transform(self, df):
        X = df.drop(columns=[c for c in DROP if c in df])
        for c in CAT:
            X[c] = X[c].map(self.maps[c]).fillna(0).astype(int)
        return X


def fit_classifier(df, seed):
    enc = Encoder().fit(df)
    model = lgb.train(dict(CLS_PARAMS, seed=seed), lgb.Dataset(enc.transform(df), df.y, categorical_feature=CAT),
                      CLS_ROUNDS)
    return enc, model


def fit_ranker(df, seed):
    enc = Encoder().fit(df)
    d = df.sort_values('chat_id', kind='stable')
    groups = d.groupby('chat_id', sort=False).size().loc[d.chat_id.unique()].values
    model = lgb.train(dict(RANK_PARAMS, seed=seed),
                      lgb.Dataset(enc.transform(d), d.y, group=groups, categorical_feature=CAT), RANK_ROUNDS)
    return enc, model


def level1_scores(df, fit_df, seeds):
    cls = np.zeros(len(df))
    rank = np.zeros(len(df))
    for seed in seeds:
        e1, m1 = fit_classifier(fit_df, seed)
        e2, m2 = fit_ranker(fit_df, seed)
        cls += m1.predict(e1.transform(df)) / len(seeds)
        rank += m2.predict(e2.transform(df)) / len(seeds)
    return cls, rank


def blend_and_gate_features(df, cls, rank):
    d = df.copy()
    d['s1'] = cls
    d['rk'] = rank
    d['rkp'] = d.groupby('chat_id').rk.transform(lambda x: np.exp(x - x.max()) / np.exp(x - x.max()).sum())
    d['blend'] = 0.5 * d.s1 + 0.5 * d.rkp * d.groupby('chat_id').s1.transform('max')
    best = d.sort_values('blend', ascending=False).drop_duplicates('chat_id').set_index('chat_id')
    g = d.groupby('chat_id')
    F = pd.DataFrame({
        's1_max': g.s1.max(), 's1_sum': g.s1.sum(),
        's1_2': g.s1.apply(lambda x: x.nlargest(2).iloc[-1] if len(x) > 1 else 0),
        'n': g.size(), 'blend': best.blend, 'lr_dlg': g.lr_dlg.first(), 'lr_ctx_max': g.lr_ctx.max(),
        'nmsg': g.nmsg.first(), 'nb': g.nb.first(),
    })
    F['vertical'] = best.vertical.reindex(F.index).map({v: i for i, v in enumerate(VERTS)})
    for c in TOP_COLS:
        F['top_' + c] = best[c]
    return best.reindex(F.index), F


def metric(gold, pred, vert):
    res = {}
    for v in VERTS:
        P = T = C = 0
        for cid, g in gold.items():
            if vert[cid] != v:
                continue
            p = pred.get(cid, 'NONE')
            P += p != 'NONE'
            T += g != 'NONE'
            C += p != 'NONE' and p == g
        res[v] = 2 * C / (P + T) if P + T else 0.0
    res['macro'] = sum(res[v] for v in VERTS) / 4
    return res


def apply_thresholds(best, thr, ids):
    pred = {cid: 'NONE' for cid in ids}
    for cid, r in best.iterrows():
        if cid in pred and r.s >= thr[r.vertical]:
            pred[cid] = r.txt
    return pred


def tune_thresholds(best, gold, vert, grid=np.arange(0.05, 0.95, 0.01)):
    gold_s = pd.Series(gold)
    thr = {}
    for v in VERTS:
        ids = [c for c in gold if vert[c] == v]
        b = best[best.index.isin(ids)]
        T = sum(gold[c] != 'NONE' for c in ids)
        best_f, best_t = -1.0, 0.5
        for t in grid:
            on = b.s >= t
            P = int(on.sum())
            C = int((on & (b.txt == gold_s.reindex(b.index))).sum())
            f = 2 * C / (P + T) if P + T else 0.0
            if f > best_f:
                best_f, best_t = f, t
        thr[v] = round(float(best_t), 2)
    return thr


def fit_predict(train_c, gold, vert, test_c, seeds=(0,)):
    cls = np.zeros(len(train_c))
    rank = np.zeros(len(train_c))
    for a, b in GroupKFold(5).split(train_c, train_c.y, train_c.chat_id):
        cls[b], rank[b] = level1_scores(train_c.iloc[b], train_c.iloc[a], seeds)
    best_tr, F_tr = blend_and_gate_features(train_c, cls, rank)
    y = np.array([gold[c] != 'NONE' and best_tr.loc[c].txt == gold[c] for c in F_tr.index]).astype(int)

    gate_oof = np.zeros(len(F_tr))
    for a, b in KFold(5, shuffle=True, random_state=0).split(F_tr):
        m = lgb.train(GATE_PARAMS, lgb.Dataset(F_tr.iloc[a], y[a], categorical_feature=['vertical']), GATE_ROUNDS)
        gate_oof[b] = m.predict(F_tr.iloc[b])
    oof = best_tr[['vertical', 'txt']].copy()
    oof['s'] = 0.5 * gate_oof + 0.5 * best_tr.blend.values
    thr = tune_thresholds(oof, gold, vert)
    oof_score = metric(gold, apply_thresholds(oof, thr, gold.keys()), vert)

    cls_te, rank_te = level1_scores(test_c, train_c, seeds)
    best_te, F_te = blend_and_gate_features(test_c, cls_te, rank_te)
    gate = lgb.train(GATE_PARAMS, lgb.Dataset(F_tr, y, categorical_feature=['vertical']), GATE_ROUNDS)
    out = best_te[['vertical', 'txt']].copy()
    out['s'] = 0.5 * gate.predict(F_te[F_tr.columns]) + 0.5 * best_te.blend.values
    return out, thr, oof_score
