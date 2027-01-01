"""日报正文中的气候日、是否正式与最高气温。只作代理核对，不是结算标签。"""

import re
from datetime import date

MONTHS = {m: i for i, m in enumerate("JANUARY FEBRUARY MARCH APRIL MAY JUNE JULY AUGUST SEPTEMBER OCTOBER NOVEMBER DECEMBER".split(), 1)}
SUMMARY = re.compile(r"CLIMATE\s+SUMMARY\s+FOR\s+([A-Z]+)\s+(\d{1,2})\s+(\d{4})")
MAXIMUM = re.compile(r"TEMPERATURE \(F\)[^\n]*\n\s*(YESTERDAY|TODAY)[^\n]*\n\s*MAXIMUM[ \t]+(\S+)")
WHOLE = re.compile(r"-?[0-9]+")


def maximum(text: str) -> tuple[date, bool | None, int | None] | None:
    """(气候日, 是否正式, 最高华氏度)。气候日认不出或有歧义时整个为空；温度栏须整栏为整数，否则只留该项为空，不截取、不猜。"""
    days, highs = SUMMARY.findall(text), MAXIMUM.findall(text)
    if len(days) != 1:
        return None
    month, day, year = days[0]
    when, value = highs[0] if len(highs) == 1 else (None, "")
    try:
        return date(int(year), MONTHS[month], int(day)), when and when == "YESTERDAY", int(value) if WHOLE.fullmatch(value) else None
    except (KeyError, ValueError):
        return None
