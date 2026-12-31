"""气候日边界。按当地标准时间统计，全年不随夏令时移动。"""

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class Station:
    code: str
    zone: str
    standard_offset_h: int


STATIONS = {s.code: s for s in (Station("KNYC", "America/New_York", -5), Station("KMDW", "America/Chicago", -6))}


def _bounds(day: date, tz) -> tuple[int, int]:
    return tuple(int(datetime(d.year, d.month, d.day, tzinfo=tz).timestamp()) * 10**9 for d in (day, day + timedelta(days=1)))


def climate_day(station: Station, day: date) -> tuple[int, int]:
    """[开始, 结束)，UTC 纳秒，恒为 24 小时。"""
    return _bounds(day, timezone(timedelta(hours=station.standard_offset_h)))


def civil_day(station: Station, day: date) -> tuple[int, int]:
    """民用日。只用来判断日界是否影响结果，因为结算源未说明其日界。"""
    return _bounds(day, ZoneInfo(station.zone))


def climate_date(station: Station, at_ns: int) -> date:
    return (datetime.fromtimestamp(at_ns // 10**9, UTC) + timedelta(hours=station.standard_offset_h)).date()
