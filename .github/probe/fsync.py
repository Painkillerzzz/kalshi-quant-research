"""临时测量（issue #145）：各种刷盘一次要多久，只输出毫秒。"""
import fcntl, os, sqlite3, statistics, tempfile, time

def ms(f, n=60):
    out = []
    for _ in range(n):
        t = time.perf_counter(); f(); out.append((time.perf_counter() - t) * 1000)
    return f"中位数 {statistics.median(out):.2f}，最大 {max(out):.2f}"

d = tempfile.mkdtemp(); f = open(d + "/f", "wb", buffering=0)
print("[fsync] fsync", ms(lambda: (f.write(b"x" * 4096), os.fsync(f.fileno()))))
if full := getattr(fcntl, "F_FULLFSYNC", None):
    print("[fsync] F_FULLFSYNC", ms(lambda: (f.write(b"x" * 4096), fcntl.fcntl(f.fileno(), full))))
for on in ("OFF", "ON"):
    db = sqlite3.connect(f"{d}/{on}.db", isolation_level=None)
    for p in ("journal_mode=WAL", "synchronous=FULL", f"fullfsync={on}", f"checkpoint_fullfsync={on}"):
        db.execute("PRAGMA " + p)
    db.execute("create table t(x)")
    print(f"[fsync] sqlite fullfsync={on}", ms(lambda: db.execute("insert into t values(1)")))
