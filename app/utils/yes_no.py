from __future__ import annotations

import re


def parse_yes_no(text: str) -> str | None:
    """
    'yes' | 'no' | None, если не распознано.

    Примеры yes: да, д, y, yes, ага, ок
    Примеры no:  нет, н, n, no, отмена
    """

    t = (text or '').lower().strip()
    t = re.sub(r'[.!?…,]+$', '', t).strip()
    t = re.sub(r'\s+', ' ', t)

    if not t:
        return None

    # одно слово / короткая фраза целиком
    yes_exact = {
        'д', 'да', 'y', 'yes', 'yeah', 'yep',
        'ага', 'угу', 'ок', 'ok', 'okay',
        'хорошо', 'ладно', 'конечно', 'согласен', 'согласна',
        'запомни', 'давай',
    }
    no_exact = {
        'н', 'нет', 'n', 'no', 'nope',
        'отмена', 'отменить', 'cancel',
        'не надо', 'не нужно', 'не запоминай',
    }

    if t in yes_exact:
        return 'yes'
    if t in no_exact:
        return 'no'

    # «да, запомни» / «нет, не надо»
    if t.startswith('да') and len(t) <= 24:
        if any(x in t for x in ('нет', 'не надо', 'не нужно')):
            return 'no'
        return 'yes'
    if t.startswith('нет') or t.startswith('не '):
        return 'no'

    return None


def is_yes(text: str) -> bool:
    return parse_yes_no(text) == 'yes'


def is_no(text: str) -> bool:
    return parse_yes_no(text) == 'no'