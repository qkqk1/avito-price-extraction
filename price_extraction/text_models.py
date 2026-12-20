import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from scipy.sparse import hstack

def ctx_text(df, raw):
    P = {cid: json.loads(p) for cid, p in zip(raw.chat_id, raw.payload)}
    out = []
    for cid, bi, s, e in zip(df.chat_id, df.bi, df.start, df.end):
        msgs = [m['text'] for m in P[cid] if not m['side']]
        t = msgs[bi]
        out.append((t[max(0, s-50):s].lower(), t[s:e].lower(), t[e:e+50].lower()))
    return out

def dlg_text(raw):
    res = []
    for p, v in zip(raw.payload, raw.vertical):
        ms = json.loads(p)
        res.append(v + ' ' + ' '.join(('Б: ' if not m['side'] else 'П: ') + m['text'] for m in ms)[-3000:].lower())
    return res

def vec_ctx(ctx, fit=None):
    L = [a for a, b, c in ctx]; C = [b for a, b, c in ctx]; R = [c for a, b, c in ctx]
    if fit is None:
        fit = [TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), min_df=3, max_features=60000, sublinear_tf=True) for _ in range(3)]
        Xs = [f.fit_transform(x) for f, x in zip(fit, (L, C, R))]
    else:
        Xs = [f.transform(x) for f, x in zip(fit, (L, C, R))]
    return hstack(Xs).tocsr(), fit

def oof_and_full(Xtr_text, y, groups, Xte_texts, vecfun, C=2.0, k=5):
    oof = np.zeros(len(y))
    for tri, vai in GroupKFold(k).split(np.zeros(len(y)), y, groups):
        Xa, f = vecfun([Xtr_text[i] for i in tri]); Xb, _ = vecfun([Xtr_text[i] for i in vai], f)
        lr = LogisticRegression(C=C, max_iter=2000).fit(Xa, y[tri]); oof[vai] = lr.predict_proba(Xb)[:, 1]
    Xa, f = vecfun(Xtr_text); lr = LogisticRegression(C=C, max_iter=2000).fit(Xa, y)
    return oof, [lr.predict_proba(vecfun(t, f)[0])[:, 1] for t in Xte_texts]

def vec_dlg(txt, fit=None):
    if fit is None:
        fit = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=3, max_features=150000, sublinear_tf=True)
        return fit.fit_transform(txt), fit
    return fit.transform(txt), fit

def add_stack(train_c, train_raw, others):
    ctr = ctx_text(train_c, train_raw)
    oc, oth_c = oof_and_full(ctr, train_c.y.values, train_c.chat_id.values, [ctx_text(c, r) for c, r in others], vec_ctx)
    dtr = dlg_text(train_raw); yd = (train_raw.target != 'NONE').astype(int).values
    od, oth_d = oof_and_full(dtr, yd, train_raw.chat_id.values, [dlg_text(r) for c, r in others], vec_dlg, C=4.0)
    tc = train_c.copy(); tc['lr_ctx'] = oc; tc['lr_dlg'] = tc.chat_id.map(dict(zip(train_raw.chat_id, od)))
    outs = []
    for (c, r), sc, sd in zip(others, oth_c, oth_d):
        c = c.copy(); c['lr_ctx'] = sc; c['lr_dlg'] = c.chat_id.map(dict(zip(r.chat_id, sd))); outs.append(c)
    return tc, outs
