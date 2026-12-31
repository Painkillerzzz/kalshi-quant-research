"""被测子进程：提交一条意图，在指定位置把自己杀死。用法：oms_crash_child.py 目录 位置"""

import os
import signal
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "src")]

from oms_fakes import intent  # noqa: E402
from test_oms import World  # noqa: E402

path, where = Path(sys.argv[1]), sys.argv[2]


def die(*_):
    os.kill(os.getpid(), signal.SIGKILL)


world = World(path)
oms = world.start()
real = world.venue.submit

if where == "in_reservation":  # 预留已执行，事务未提交
    oms._save = die
elif where == "before_send":  # 预留与日志已提交，尚未进入发送
    oms._send = die
elif where == "before_request":  # 已记为发送中，请求未到达
    world.venue.submit = die
elif where == "after_accept":  # 对方已受理，回报未到
    def submit(*args):
        real(*args)
        die()
    world.venue.submit = submit
elif where == "after_fill_received":  # 成交已送达，尚未提交
    oms.submit(intent())
    oms.account.book = die
    oms.on_fills(world.venue.fills())
oms.submit(intent())
