import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from price_extraction.candidates import gen, parse_value
from price_extraction.ranker import metric


def spans(text):
    return [text[a:b] for a, b in gen(text)]


def test_metric_matches_task_example():
    gold = {'007': '13 тысяч', '008': 'NONE', '009': '8.5к', '010': 'шесть сотен', '011': 'NONE'}
    pred = {'007': '13 тысяч', '008': '1 лям', '009': '8к', '010': 'NONE', '011': 'NONE'}
    vert = {k: 'Goods' for k in gold}
    assert abs(metric(gold, pred, vert)['Goods'] - 1 / 3) < 1e-9


def test_candidates_keep_original_spelling():
    assert '12,5к' in spans('За 12,5к заберу')
    assert '13 тысяч' in spans('Ну максимум 13 тысяч.')
    assert '1 600 т.р.' in spans('за 1 600 т.р. отдадите?')
    assert '3,7-3,8' in spans('3,7-3,8 готов')


def test_parse_value():
    assert parse_value('12,5к') == 12500
    assert parse_value('1 600 т.р.') == 1_600_000
    assert parse_value('2,8 млн') == 2_800_000


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('all tests passed')
