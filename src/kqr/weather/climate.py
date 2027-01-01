"""日报正文中的气候日、是否正式与最高气温。只作代理核对，不是结算标签。"""

import re
from datetime import date

MONTHS = {m: i for i, m in enumerate("JANUARY FEBRUARY MARCH APRIL MAY JUNE JULY AUGUST SEPTEMBER OCTOBER NOVEMBER DECEMBER".split(), 1)}
SUMMARY = re.compile(r"CLIMATE\s+SUMMARY\s+FOR\s+([A-Z]+)\s+(\d{1,2})\s+(\d{4})")
MAXIMUM = re.compile(r"TEMPERATURE \(F\)[^\n]*\n\s*(YESTERDAY|TODAY)[^\n]*\n\s*MAXIMUM\s+(-?\d+)\b")


def maximum(text: str) -> tuple[date, bool, int] | None:
    """(气候日, 是否正式, 最高华氏度)。认不出或有歧义时为空，不猜。"""
    days, highs = SUMMARY.findall(text), MAXIMUM.findall(text)
    if len(days) != 1 or len(highs) != 1:
        return None
    (month, day, year), (when, value) = days[0], highs[0]
    try:
        return date(int(year), MONTHS[month], int(day)), when == "YESTERDAY", int(value)
    except (KeyError, ValueError):
        return None
