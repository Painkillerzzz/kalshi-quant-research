"""登记批次清单，可在封段后、返回前强杀自己。第三个参数为清单中 B 的路径。"""

import os
import signal
import sys
from pathlib import Path

from kqr.external.batches import BatchPlan, Input
from kqr.external.capture import register_plan
from kqr.ingest.segments import SegmentStore

root, point, b = Path(sys.argv[1]), sys.argv[2], sys.argv[3]


def fault(name):
    if name == point:
        os.kill(os.getpid(), signal.SIGKILL)


with SegmentStore(root, environment="synthetic", fault=fault) as s:
    register_plan(s, BatchPlan("synthetic", "noaa_gfs", "synthetic-nwp", "f000-f001", "R1", (Input("A", "/run/a.grib2", "grib2"), Input("B", b, "grib2"))))
