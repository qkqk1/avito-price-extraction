import re, json, math
import numpy as np
from .candidates import gen, tokenize, ttype, parse_value

KW = {
 'k_za': r'(^|\s)за\s*$', 'k_do': r'(^|\s)до\s*$', 'k_max': r'максимум|макс\b|потолок|край|предел', 'k_budget': r'бюджет',
 'k_mogu': r'могу|готов|предлож|дам|даю|возьм|забер|куплю|отдад|отдаш|уступ|сдадит|рассмотр|устроит',
 'k_q': r'\?', 'k_skid': r'скидк|скинь|скинет|уступ|сбрось|минус', 'k_dost': r'достав|пересыл|сдэк|почт|отправк',
 'k_obm': r'обмен|доплат|меня', 'k_size': r'размер|рост|см\b|мм\b|кг\b|грам|литр|\bл\b|гб|gb|дюйм',
 'k_year': r'\bгод|г\.в|года', 'k_km': r'км|пробег|тыс\.?\s*км', 'k_time': r'час|минут|утр|вечер|сегодня|завтра|числ',
 'k_room': r'комн|этаж|кв\.?м|м2|соток|сот\b|квадрат', 'k_month': r'мес|месяц|сутк|ночь|день', 'k_phone': r'тел|номер|звон|whatsapp|ватсап',
 'k_nal': r'налич|нал\b|перевод|сразу|сегодня', 'k_torg': r'торг|цен[аеуы]|последн|окончат|стоимост', 'k_pre': r'предоплат|аванс|залог|задат',
}
KWC = {k: re.compile(v, re.I) for k, v in KW.items()}
MSGKW = {'m_offer': r'отдад|отдаш|забер|за\s+\d|готов|предлага|могу предлож|уступ', 'm_q_price': r'сколько|какая цена|последняя цена|торг',
         'm_no': r'дорого|не\s+интерес|передумал', 'm_sell': r'продаю|продам|отдам'}
MSGKWC = {k: re.compile(v, re.I) for k, v in MSGKW.items()}

def norm_word(w):
    return w.lower()

def dialog_cands(payload, vertical):
    p = json.loads(payload)
    rows = []
    seller_vals = []
    for m in p:
        if m['side']:
            for s, e in gen(m['text']):
                v = parse_value(m['text'][s:e])
                if v: seller_vals.append(v)
    bidx = [i for i, m in enumerate(p) if not m['side']]
    nb = len(bidx)
    msgs_with_c = []
    for bi, i in enumerate(bidx):
        t = p[i]['text']
        sp = gen(t)
        if sp: msgs_with_c.append(bi)
        spset = set(sp)
        for s, e in sp:
            txt = t[s:e]
            toks = tokenize(txt)
            pat = ''.join((ttype(x[0]) or 'o') for x in toks)
            left = t[max(0, s - 40):s]; right = t[e:e + 40]
            lw = re.findall(r'[A-Za-zА-Яа-яЁё]+', left); rw = re.findall(r'[A-Za-zА-Яа-яЁё]+', right)
            longer_right = any(a == s and b > e for a, b in spset)
            longer_left = any(b == e and a < s for a, b in spset)
            rs = right.lstrip(' \u00a0'); ls = left.rstrip(' \u00a0')
            d = dict(
                vertical=vertical, txt=txt, pat=pat, ntok=len(toks), nchar=len(txt), has_d=int(any(c.isdigit() for c in txt)),
                has_W=int('W' in pat), has_M=int('M' in pat), has_C=int('C' in pat), end_dot=int(txt.endswith('.')),
                has_space=int(' ' in txt or '\u00a0' in txt), has_dotc=int('.' in txt), has_comma=int(',' in txt),
                start_digit=int(txt[0].isdigit()), last_type=pat[-1], first_type=pat[0],
                longer_right=int(longer_right), longer_left=int(longer_left),
                next_ch=rs[:1] if rs else '<E>', prev_ch=ls[-1:] if ls else '<S>',
                gap_r=len(right) - len(rs), gap_l=len(left) - len(ls),
                attached_r=int(bool(right) and right[0].isalnum()), attached_l=int(bool(left) and left[-1].isalnum()),
                lw1=norm_word(lw[-1]) if lw else '', lw2=norm_word(lw[-2]) if len(lw) > 1 else '',
                rw1=norm_word(rw[0]) if rw else '', rw2=norm_word(rw[1]) if len(rw) > 1 else '',
                bi=bi, bi_from_end=nb - 1 - bi, nb=nb, gi=i, gi_from_end=len(p) - 1 - i, nmsg=len(p),
                pos_in_msg=s / max(1, len(t)), msg_len=len(t), n_c_msg=len(sp), start=s, end=e,
                digit_run=max([len(x) for x in re.findall(r'\d+', txt)] or [0]),
            )
            for k, rx in KWC.items():
                d[k + '_L'] = int(bool(rx.search(left[-20:])))
                d[k + '_R'] = int(bool(rx.search(right[:20])))
            for k, rx in MSGKWC.items():
                d[k] = int(bool(rx.search(t)))
            v = parse_value(txt)
            d['val'] = math.log10(v + 1) if v else np.nan
            d['_v'] = v
            d['yearlike'] = int(v is not None and 1950 <= v <= 2030 and pat == 'N')
            d['phonelike'] = int(bool(re.search(r'\d{9,}', txt.replace(' ', ''))) and txt.replace(' ', '')[:1] in '789+')
            sv = max(seller_vals) if seller_vals else None
            d['seller_max'] = math.log10(sv + 1) if sv else np.nan
            d['r_seller_max'] = (v / sv) if (v and sv) else np.nan
            d['eq_seller'] = int(v is not None and any(abs(v - x) < 1e-6 for x in seller_vals))
            d['n_seller_vals'] = len(seller_vals)
            rows.append(d)
    vals = [r['_v'] for r in rows if r['_v']]
    nmc = len(msgs_with_c)
    lastc = msgs_with_c[-1] if msgs_with_c else -1
    for r in rows:
        v = r['_v']
        r['n_cand'] = len(rows); r['n_msgs_c'] = nmc
        r['is_last_cmsg'] = int(r['bi'] == lastc)
        r['cmsg_rank_from_end'] = (len([b for b in msgs_with_c if b > r['bi']]))
        if v and vals:
            mx = max(vals); md = float(np.median(vals))
            r['r_max'] = v / mx; r['r_med'] = v / md if md else np.nan
            r['v_rank'] = len(set(x for x in vals if x > v))
            r['n_dist_vals'] = len(set(vals))
            r['same_v_cnt'] = sum(1 for x in vals if abs(x - v) < 1e-6)
        else:
            r['r_max'] = r['r_med'] = r['v_rank'] = np.nan; r['n_dist_vals'] = len(set(vals)); r['same_v_cnt'] = 0
        r['n_var_start'] = sum(1 for q in rows if q['bi'] == r['bi'] and q['start'] == r['start'])
    return rows

CAT = ['vertical', 'pat', 'last_type', 'first_type', 'next_ch', 'prev_ch', 'lw1', 'lw2', 'rw1', 'rw2']
