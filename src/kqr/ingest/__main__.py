"""公开目录采集入口：python -m kqr.ingest --environment prod --series <系列> --data-dir <目录>"""

import argparse
import sys
from pathlib import Path

from kqr.ingest.catalog import capture_series
from kqr.ingest.rest import Endpoint, PaginationError, ReadClient, RequestFailed, RequestRefused
from kqr.ingest.scopes import ScopeRefused
from kqr.ingest.segments import SegmentStore, StoreFailed


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="只读采集公开市场目录，不需要密钥")
    p.add_argument("--environment", required=True, choices=["prod", "demo", "synthetic"])
    p.add_argument("--series", required=True, action="append")
    p.add_argument("--data-dir", required=True, type=Path)
    p.add_argument("--loopback-port", type=int, help="仅用于 synthetic")
    a = p.parse_args(argv)
    try:
        client = ReadClient(Endpoint(a.environment, a.loopback_port))
        with SegmentStore(a.data_dir, environment=a.environment, config={"series": a.series}) as store:
            for s in a.series:
                print(f"{s}: {capture_series(store, client, s)} 条市场观测")
            if store.damages:
                print(f"警告：{len(store.damages)} 个段中部损坏，已移入 damaged/，相应时段不可认证", file=sys.stderr)
                return 3
    except (RequestRefused, RequestFailed, PaginationError, ScopeRefused, StoreFailed) as e:
        print(f"采集中止：{e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
