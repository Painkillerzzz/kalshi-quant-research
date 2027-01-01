"""NBA 合成夹具：球队、规则文本与价格全部虚构，只有页面结构与公开接口相同。"""

import json
from datetime import UTC, datetime

from kqr.core.canonical import utc_ns
from kqr.nba.fixtures import SERIES, NbaCatalog, event_day
from kqr.nba.rules import Approval, GameRule, fingerprint

ENV, MIN, HOUR, DAY = "synthetic", 60 * 10**9, 3600 * 10**9, 86400 * 10**9
T0 = utc_ns("2030-01-04T12:00:00Z")
TERMS = "f" * 64
URL = "https://assets.kalshi.com/contract_terms/SYN.pdf"
SOURCES = ("Synthetic League",)
RULE = GameRule("synthetic-winner-48h/1", "included", 48 * HOUR, "exchange_fair_price", "Synthetic League")
STARTS = {"AAABBB": "2030-01-05T00:00:00Z", "CCCDDD": "2030-01-05T01:00:00Z", "EEEFFF": "2030-01-05T03:30:00Z"}  # 前两场时间重叠


def iso(at_ns):
    return datetime.fromtimestamp(at_ns // 10**9, UTC).isoformat().replace("+00:00", "Z")


def event(pair, day="30JAN04"):
    return f"{SERIES}-{day}{pair}"


def rules_text(own, pair, day="Jan 4, 2030"):
    return f"If Club {own} wins the Club {pair[:3]} vs Club {pair[3:]} synthetic game set for {day}, pay one dollar."


def market(pair, own, *, bid=("0.4800", "100.00"), ask=("0.5000", "100.00"), **kw):
    """pair 为 客队+主队。"""
    return {
        "ticker": f"{event(pair)}-{own}", "event_ticker": event(pair), "market_type": "binary", "strike_type": "structured", "notional_value_dollars": "1.0000", "settlement_bounds_type": "default",
        "custom_strike": {"basketball_team": f"team-{own}"}, "yes_sub_title": f"Club {own}", "status": "active", "exchange_index": 3,
        "open_time": "2030-01-01T00:00:00Z", "close_time": "2030-01-07T03:30:00Z", "rules_primary": rules_text(own, pair), "rules_secondary": "Synthetic void terms.", "early_close_condition": "Closes early.",
        "yes_bid_dollars": bid[0], "yes_bid_size_fp": bid[1], "yes_ask_dollars": ask[0], "yes_ask_size_fp": ask[1], **kw,
    }  # fmt: skip


def pair_markets(pair, **kw):
    return [market(pair, pair[:3], **kw), market(pair, pair[3:], **kw)]


def milestone(pair, start=None, updated="2030-01-04T06:00:00Z", *, status="scheduled", mid=None, past=(), **details):
    return {
        "id": mid or f"game-{pair}", "type": "basketball_game", "start_date": start or STARTS[pair], "last_updated_ts": updated,
        "details": {"main_game_event_ticker": event(pair), "league": "NBA", "season_type": "REG", "status": status, "away_team_id": f"team-{pair[:3]}", "home_team_id": f"team-{pair[3:]}",
                    "away_last_games": list(past), "home_last_games": [], **details},
    }  # fmt: skip


class Pages:
    """按收到先后累积的留存记录。"""

    def __init__(self):
        self.rows = []

    def add(self, at, kind="rest_page", **kw):
        n = len(self.rows)
        self.rows.append({"kind": kind, "environment": ENV, "received_at_ns": at, "ingest_seq": n, "raw_ref": f"p:{n}", **kw})
        return self

    def page(self, at, path, body, **params):
        return self.add(at, path=path, params=params, raw=json.dumps(body))

    def series(self, at, sha=TERMS, sources=SOURCES):
        self.page(at, f"/series/{SERIES}", {"series": {"ticker": SERIES, "settlement_sources": [{"name": s} for s in sources], "contract_terms_url": URL, "fee_type": "quadratic_with_maker_fees", "fee_multiplier": 1}})
        return self.add(at, "contract_terms", url=URL, blob_sha256=sha)

    def markets(self, at, rows):
        return self.page(at, "/markets", {"markets": rows, "cursor": ""}, series_ticker=SERIES)

    def fixture(self, at, pair, *args, rows=None, **kw):
        return self.page(at, "/milestones", {"milestones": [milestone(pair, *args, **kw)] if rows is None else rows, "cursor": ""}, related_event_ticker=event(pair))

    def catalog(self, approvals=None):
        return NbaCatalog(self.rows, ENV, APPROVED if approvals is None else approvals)


def standard(at=T0, pairs=tuple(STARTS)):
    p = Pages().series(at)
    p.markets(at, [m for pair in pairs for m in pair_markets(pair)])
    for pair in pairs:
        p.fixture(at, pair)
    return p


def prints(pair="AAABBB"):
    a, b = pair_markets(pair)
    names = a["yes_sub_title"], b["yes_sub_title"]
    return {fingerprint(a, names, event_day(a["event_ticker"]), SOURCES), fingerprint(b, names[::-1], event_day(b["event_ticker"]), SOURCES)}


APPROVED = tuple(Approval(ENV, f, TERMS, RULE, "mapped", "合成") for f in prints())
