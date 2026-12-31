"""天气定时采集入口：python -m kqr.external --environment prod --config weather.json --data-dir <目录>"""

import argparse
import json
import signal
import sys
from pathlib import Path

from kqr.external.capture import HOSTS, ObjectClient
from kqr.external.schedule import WeatherConfig, WeatherSchedule, forever
from kqr.ingest.rest import RequestRefused
from kqr.ingest.segments import SegmentStore, StoreFailed


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="定时采集公开天气数据，不需要密钥")
    p.add_argument("--environment", required=True, choices=["prod", "synthetic"])
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--data-dir", required=True, type=Path, help="须与盘口录制分开：一个目录只允许一个写进程")
    p.add_argument("--once", action="store_true", help="执行一次到期任务后退出")
    p.add_argument("--loopback-port", type=int, help="仅用于 synthetic")
    a = p.parse_args(argv)
    if (a.environment == "synthetic") != (a.loopback_port is not None):
        p.error("--loopback-port 与 synthetic 必须同时使用")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # 正常退出以便封段
    try:
        config = WeatherConfig.from_dict(json.loads(a.config.read_text()))
        clients = {s: ObjectClient(s, a.loopback_port) for s in HOSTS}
        with SegmentStore(a.data_dir, environment=a.environment, config={"weather": json.loads(a.config.read_text())}) as store:
            forever(WeatherSchedule(store, clients, config), ticks=1 if a.once else None)
    except KeyboardInterrupt:
        return 0
    except (RequestRefused, StoreFailed, ValueError, OSError) as e:
        print(f"采集中止：{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
