import re

NUMW = {
 'ноль':0,'один':1,'одну':1,'одна':1,'два':2,'две':2,'три':3,'четыре':4,'пять':5,'шесть':6,'семь':7,'восемь':8,'девять':9,
 'десять':10,'одиннадцать':11,'двенадцать':12,'тринадцать':13,'четырнадцать':14,'пятнадцать':15,'шестнадцать':16,
 'семнадцать':17,'восемнадцать':18,'девятнадцать':19,'двадцать':20,'тридцать':30,'сорок':40,'пятьдесят':50,'пятьдисят':50,
 'пятьсят':50,'шестьдесят':60,'семьдесят':70,'восемьдесят':80,'девяносто':90,'сто':100,'двести':200,'триста':300,
 'четыреста':400,'пятьсот':500,'шестьсот':600,'семьсот':700,'восемьсот':800,'девятьсот':900,'двестиписят':250,
 'трёхсот':300,'трехсот':300,'полтинник':50,'полтос':50,'сотку':100,'сотка':100,'сотня':100,'сотни':100,'сотен':100,
 'десятку':10,'десятка':10,'пятёрку':5,'пятерку':5,'пятерка':5,'единичку':1,'полтора':1.5,'полторы':1.5,
 'пару':2,'пара':2,'косарь':1000,'косаря':1000,'косарей':1000,'штуку':1000,'штука':1000,'штук':1000,
 'полмиллиона':5e5,'пол':0.5,'полцены':0,
}
MULT_RE = re.compile(r'^(к|k|кк|тр|т|тыс|тысяч\w*|тыщ\w*|тысяч|тысячу|тысяча|тысячи|тч|тт|млн|млн\w*|миллион\w*|милион\w*|мильон\w*|мил|мл|млр\w*|лям\w*|лимон\w*|ляма|лямов|чик|тысч\w*|тыс\w*|м|тис\w*|тиш\w*|тыч\w*|тсч|тыр|тым|рт|мр|лур)$', re.I)
CUR_RE = re.compile(r'^(р|руб\w*|рубл\w*|₽|\$|доллар\w*|долл\w*|евро|€|у\.?е|р\.?|т\.?р\.?|тр\.?|рэ|бакс\w*|сом\w*|тенге|нал|ку|коммуналк\w*|счетчик\w*|счётчик\w*|ндс|мес|месяц\w*|сутки|сут|час|ежемесячн\w*)$', re.I)
TOK_RE = re.compile(r'\d+(?:[.,]\d+)*|[A-Za-zА-Яа-яЁё]+|[₽$€]|\S', re.U)

def ttype(t):
    tl = t.lower()
    if t[0].isdigit(): return 'N'
    if tl in NUMW: return 'W'
    if MULT_RE.match(tl): return 'M'
    if CUR_RE.match(tl): return 'C'
    return None

CONN_P = {'-', '–', '+', '/', "'", '’'}
CONN_W = {'с', 'в'}

def tokenize(text):
    return [(m.group(), m.start(), m.end()) for m in TOK_RE.finditer(text)]

def gen(text, maxtok=8):
    toks = tokenize(text)
    types = []
    for t, a, b in toks:
        tt = ttype(t)
        if tt is None:
            if t in CONN_P: tt = 'P'
            elif t.lower() in CONN_W: tt = 'X'
        types.append(tt)
    out = set()
    n = len(toks)
    for i in range(n):
        if types[i] not in ('N', 'W', 'M'): continue
        has_core = False
        for j in range(i, min(n, i + maxtok)):
            if j > i:
                gap = text[toks[j-1][2]:toks[j][1]]
                if len(gap) > 2 or (gap and set(gap) - set(' \u00a0\u202f')): break
            tj = types[j]
            if tj is None:
                if toks[j][0] == '.' and j > i: continue
                break
            if tj in ('P', 'X'):
                if j + 1 >= n: break
                nt = types[j + 1]
                if tj == 'P' and toks[j][0] in ("'", '’') and not (types[j-1] == 'N' and nt == 'N' and toks[j][1] == toks[j-1][2] and toks[j+1][1] == toks[j][2]): break
                if tj == 'X' and nt != 'C': break
                if tj == 'P' and nt is None: break
                continue
            if tj in ('N', 'W', 'M'): has_core = True
            s, e = toks[i][1], toks[j][2]
            if has_core:
                out.add((s, e))
                if e < len(text) and text[e] == '.' and tj in ('M', 'C'):
                    out.add((s, e + 1))
    return sorted(out)

def parse_value(s):
    sl = s.lower().replace('\u00a0', ' ').replace('\u202f', ' ')
    nums = re.findall(r'\d+(?:[ .,]\d+)*', sl)
    v = None
    if nums:
        x = nums[0]
        if re.fullmatch(r'\d{1,3}(?:[ .,]\d{3})+', x): v = float(re.sub(r'[ .,]', '', x))
        else:
            x2 = x.replace(' ', '').replace(',', '.')
            try: v = float(x2) if x2.count('.') <= 1 else float(x2.replace('.', ''))
            except: v = None
    else:
        words = re.findall(r'[а-яё]+', sl)
        acc = 0
        for w in words:
            if w in NUMW: acc += NUMW[w]
        v = acc if acc else None
    if v is None:
        if re.search(r'лям|лимон|милл|милион|мильон', sl): v = 1e6
        elif re.search(r'тыс|тыщ', sl): v = 1000
        else: return None
    mult = 1
    if re.search(r'млн|лям|лимон|милл|милион|мильон|\bмил\b|\bмл\b|кк', sl): mult = 1e6
    elif re.search(r'тыс|тыщ|тр|т\.р|\bт\b|\d\s*т\b|\bк\b|\d\s*к\b|k\b|тч|тт', sl): mult = 1000
    if v >= 1000 and mult == 1e6 and v < 1e5: mult = 1000
    return v * mult if v * mult < 1e12 else None
