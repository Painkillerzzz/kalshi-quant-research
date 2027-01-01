"""并行测试入口：任何一个文件失败、没有用例或放错位置，整体都不能算通过。"""

import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

TOOL = Path(__file__).parents[1] / "tools/run_tests.py"
GOOD = "def test_ok():\n    pass\n"
SKIPS = "import pytest\n@pytest.mark.skip\ndef test_marked():\n    pass\ndef test_inside():\n    pytest.skip()\n"
# 会话被提前结束，返回码为 0，最后一项本应失败却没有执行
CUT_SHORT = "import pytest\ndef test_first():\n    pass\ndef test_stop():\n    pytest.exit('stop', returncode=0)\ndef test_never_run():\n    assert False\n"


CASES = [
    ({"test_a.py": GOOD, "test_b.py": GOOD}, 0, "2 个文件，收集 2 项，执行 2 项，跳过 0 项"),
    ({"test_a.py": GOOD, "test_b.py": SKIPS}, 0, "收集 3 项，执行 1 项，跳过 2 项"),
    ({"test_a.py": GOOD, "test_b.py": CUT_SHORT}, 1, "没有跑完 tests/test_b.py::test_stop"),
    ({"test_a.py": GOOD, "test_b.py": "def test_bad():\n    assert False\n"}, 1, "失败：['test_b.py']"),
    ({"test_a.py": GOOD, "test_b.py": "x = 1\n"}, 1, "失败：['test_b.py']"),
    ({"test_a.py": GOOD, "test_b.py": "import os\nos._exit(3)\n"}, 1, "失败：['test_b.py']"),
    ({"test_a.py": GOOD, "test_b.py": "import os\ndef test_early():\n    os._exit(0)\n" + GOOD}, 1, "没有结束记录"),
    ({"test_a.py": GOOD, "sub/test_b.py": GOOD}, 1, "须直接放在 tests/ 下"),
    ({"test_a.py": GOOD, "b_test.py": GOOD}, 1, "须直接放在 tests/ 下"),
    ({}, 1, "须直接放在 tests/ 下"),
]  # fmt: skip
NAMES = ["all_pass", "skips", "cut_short", "one_fails", "no_cases", "crash", "early_zero_exit", "nested", "wrong_name", "empty"]


def verdict(tmp_path, files, code, why, history=None):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tests").mkdir()
    shutil.copy(TOOL, tmp_path / "tools")
    for name, text in files.items():
        (tmp_path / "tests" / name).parent.mkdir(exist_ok=True)
        (tmp_path / "tests" / name).write_text(text)
    if history:
        (tmp_path / "tools/test_seconds.json").write_text(history)
    r = subprocess.run([sys.executable, str(tmp_path / "tools/run_tests.py"), "2"], capture_output=True, text=True)
    assert r.returncode == code and why in r.stdout, r.stdout + r.stderr
    if code and "test_b.py" in files:
        assert "失败：['test_b.py']" in r.stdout


@pytest.mark.parametrize(("files", "code", "why"), CASES, ids=NAMES)
def test_only_a_complete_pass_counts(tmp_path, files, code, why):
    verdict(tmp_path, files, code, why)


@pytest.mark.parametrize(("files", "code", "why"), CASES, ids=NAMES)
def test_a_file_run_in_parts_gets_the_same_verdict(tmp_path, files, code, why):
    verdict(tmp_path, files, code, why, '{"test_a.py": 1, "test_b.py": 1000}')


def load():
    spec = importlib.util.spec_from_file_location("run_tests", TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


@pytest.mark.parametrize(("collected", "reports", "problem"), [
    (["a", "a"], [], "重复选中 a"),
    (["a"], [["a", "setup", "passed"], ["a", "call", "passed"]], "没有跑完 a"),
    (["a"], [["a", w, "passed"] for w in ("setup", "call", "teardown")] * 2, "没有跑完 a"),
    ([], [["b", "setup", "passed"]], "未选中却有结果 b"),
], ids=["selected_twice", "no_teardown", "ran_twice", "unselected"])  # fmt: skip
def test_every_selected_case_needs_exactly_one_full_result(collected, reports, problem):
    assert problem in load().check(collected, reports)[1]


def test_many_cases_in_any_order_are_counted_and_the_one_unfinished_is_named():
    """五万项：若每个结果都重建一次选中集合，耗时随数量平方增长。"""
    names = [f"n{i}" for i in range(50_000)]
    reports = [[n, w, "passed"] for w in ("setup", "call", "teardown") for n in reversed(names)]
    check = load().check
    assert check(names, reports) == ({"收集": 50_000, "执行": 50_000}, [])
    assert check(names, reports[:-1]) == ({"收集": 50_000, "执行": 49_999}, ["没有跑完 n0"])


def test_known_files_use_their_history_and_unknown_ones_are_estimated_by_size():
    sizes = {"test_a.py": 100, "test_b.py": 1000, "test_new.py": 1500}
    cost = load().estimator(sizes, {"test_a.py": 1, "test_b.py": 30, "test_gone.py": 99})
    assert [cost(n) for n in sizes] == [1, 30, 30]  # 每字节 0.01 与 0.03 秒，中位数 0.02
    bare = load().estimator(sizes, {})
    assert sorted(sizes, key=bare) == ["test_a.py", "test_b.py", "test_new.py"]


@pytest.mark.parametrize("text", [None, "", "[]", "null", '{"test_a.py": "x", "test_b.py": null, "test_c.py": -1, "test_d.py": NaN}', f'{{"test_a.py": {10**400}}}', "[" * 200_000])
def test_unusable_history_never_changes_what_runs(tmp_path, text):
    """历史文件缺失或损坏时照常全跑。"""
    (tmp_path / "tools").mkdir()
    (tmp_path / "tests").mkdir()
    shutil.copy(TOOL, tmp_path / "tools")
    if text is not None:
        (tmp_path / "tools/test_seconds.json").write_text(text)
    for n in "ab":
        (tmp_path / f"tests/test_{n}.py").write_text(GOOD)
    r = subprocess.run([sys.executable, str(tmp_path / "tools/run_tests.py"), "2"], capture_output=True, text=True)
    assert r.returncode == 0 and "2 个文件，收集 2 项，执行 2 项" in r.stdout, r.stdout + r.stderr


def test_a_huge_but_finite_history_cannot_stop_the_run(tmp_path):
    """PM G0-CI-176-01：新文件比唯一有历史的文件大四倍，折算溢出为无穷。过时的名称也在内，用例照常全跑。"""
    big = GOOD + "#" * (4 * len(GOOD))
    verdict(tmp_path, {"test_a.py": GOOD, "test_b.py": big, "test_c.py": GOOD}, 0, "3 个文件，收集 3 项，执行 3 项", '{"test_a.py": 1e308, "test_gone.py": 1e308}')


def test_files_dominated_by_shared_setup_are_not_split(tmp_path):
    """分份会让每份各建一次模块级夹具，总耗时反而更长。"""
    tool = load()
    for name in tool.WHOLE:
        assert (TOOL.parents[1] / "tests" / name).exists()
    name = min(tool.WHOLE)
    verdict(tmp_path, {name: "def test_x():\n    pass\ndef test_y():\n    pass\n"}, 0, "执行 2 项", f'{{"{name}": 1000}}')
    r = subprocess.run([sys.executable, str(tmp_path / "tools/run_tests.py"), "2"], capture_output=True, text=True)
    assert r.returncode == 0 and "分 2 份" not in r.stdout


def test_parts_of_a_slow_file_together_run_every_case_once(tmp_path):
    """七项分三份：编号不变，每项恰好跑一次，每份是独立进程。"""
    (tmp_path / "tools").mkdir()
    (tmp_path / "tests").mkdir()
    shutil.copy(TOOL, tmp_path / "tools")
    (tmp_path / "tools/test_seconds.json").write_text('{"test_a.py": 1000}')
    log = tmp_path / "log"
    (tmp_path / "tests/test_a.py").write_text(f"import os\nimport pytest\n@pytest.mark.parametrize('n', range(7))\ndef test_n(n):\n    with open({str(log)!r}, 'a') as f:\n        f.write(f'{{n}} {{os.getpid()}}\\n')\n")
    r = subprocess.run([sys.executable, str(tmp_path / "tools/run_tests.py"), "3"], capture_output=True, text=True)
    assert r.returncode == 0 and "1 个文件，收集 7 项，执行 7 项" in r.stdout and "分 3 份" in r.stdout, r.stdout + r.stderr
    ran = dict(line.split() for line in log.read_text().splitlines())
    assert len(log.read_text().splitlines()) == 7 and sorted(ran) == list("0123456") and len(set(ran.values())) == 3


FULL = [["a", w, "passed"] for w in ("setup", "call", "teardown")], [["b", w, "passed"] for w in ("setup", "call", "teardown")]


@pytest.mark.parametrize(("second", "problem"), [
    ((1.0, 0, {"collected": ["a", "b"], "reports": FULL[1]}, ""), None),
    ((1.0, 0, {"collected": ["a", "b"], "reports": []}, ""), "没有跑完 b"),
    ((1.0, 0, {"collected": ["a", "b"], "reports": FULL[0] + FULL[1]}, ""), "没有跑完 a"),
    ((1.0, 0, {"collected": ["b", "a"], "reports": FULL[1]}, ""), "各份收集到的用例不同"),
    ((1.0, 0, None, ""), "没有结束记录"),
    ((1.0, 3, {"collected": ["a", "b"], "reports": FULL[1]}, ""), "退出码 3"),
], ids=["complete", "left_out", "ran_twice", "collected_differently", "no_record", "bad_exit"])  # fmt: skip
def test_parts_pass_only_if_they_add_up_to_the_whole_file(second, problem):
    _, note, _, ok = load().merge([(1.0, 0, {"collected": ["a", "b"], "reports": FULL[0]}, ""), second])
    assert ok is (problem is None) and (problem or "执行 2") in note


# 夹具进程都打开同一个管道文件写心跳。写的一方全部退出后，读的一方才读到结尾，由此确认没有遗留，不必查编号；没有人读时它们会自己出错退出，另外最多活 120 秒
BEAT = "import os, sys, time\npipe = os.open(sys.argv[1], os.O_WRONLY | os.O_NONBLOCK)\nfor _ in range(1200): os.write(pipe, b'.'); time.sleep(0.1)"
WAITS = f"""import os, subprocess, sys; pipe = os.open("PIPE", os.O_WRONLY | os.O_NONBLOCK)
def test_ok(): pass
def test_stuck():
    subprocess.run([sys.executable, "-c", {BEAT!r}, "PIPE"])
"""
STUBBORN = f"""import os, signal, subprocess, sys, time; pipe = os.open("PIPE", os.O_WRONLY | os.O_NONBLOCK)
def test_stuck():
    signal.signal(signal.SIGABRT, signal.SIG_IGN)
    for _ in range(100):  # 清理期间也在不断派生
        subprocess.Popen([sys.executable, "-c", {BEAT!r}, "PIPE"])
        time.sleep(0.3)
    time.sleep(60)
"""
# 在一份测试里再跑一个入口，即本文件自己的做法
NESTED = """import subprocess, sys
from pathlib import Path
def test_inner():
    inner = subprocess.Popen([sys.executable, "INNER", "2"])
    Path("INNER.pid").write_text(str(inner.pid))
    assert inner.wait() == 0
"""
SLEEPS = "import time\ndef test_stuck():\n    time.sleep(120)\n"


def entry(root, tests, limit=6, dump=2):
    """在 root 下放一份入口与测试文件，返回入口的路径。先写的文件先跑。"""
    (root / "tools").mkdir(parents=True)
    (root / "tests").mkdir()
    text = TOOL.read_text()
    assert "\nLIMIT_SECONDS = 690" in text and "\nDUMP_SECONDS = 5" in text
    (root / "tools/run_tests.py").write_text(text.replace("\nLIMIT_SECONDS = 690", f"\nLIMIT_SECONDS = {limit}").replace("\nDUMP_SECONDS = 5", f"\nDUMP_SECONDS = {dump}"))
    for name, source in tests.items():
        (root / "tests" / name).write_text(source)
    (root / "tools/test_seconds.json").write_text(json.dumps({name: 9 - i for i, name in enumerate(tests)}))
    return root / "tools/run_tests.py"


def launch(tool):
    """PATH 为空，所以不能靠 ps 之类的外部命令。"""
    return subprocess.Popen([sys.executable, str(tool), "2"], env={"PATH": "", "COLUMNS": "20"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


@pytest.fixture
def beats(tmp_path):
    """心跳管道：start() 等到第一次心跳，gone() 确认写的一方已全部退出，且之后没有新的。"""
    path = tmp_path / "beats"
    os.mkfifo(path)
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)

    def read():
        """返回读到的字节；还有进程开着管道但没有新心跳时为 None。"""
        try:
            return os.read(fd, 1 << 16)
        except BlockingIOError:
            return None

    def wait(found, seconds):
        until = time.monotonic() + seconds
        while not (ok := found(read())) and time.monotonic() < until:
            time.sleep(0.02)
        return ok

    yield SimpleNamespace(path=path, start=lambda: wait(bool, 40), gone=lambda: wait(lambda got: got == b"", 10) and not wait(lambda got: got != b"", 1))
    os.close(fd)


@pytest.mark.parametrize(("body", "where"), [(WAITS, 'test_b.py", line 4 in test_stuck'), (STUBBORN, "")], ids=["waits_for_a_child", "ignores_abort_and_keeps_spawning"])
def test_a_stuck_file_is_named_and_all_its_processes_are_stopped(tmp_path, beats, body, where):
    """一台 macOS 上曾有文件卡到工作流限时，日志里没有它的名字。"""
    p = launch(entry(tmp_path / "x", {"test_b.py": body.replace("PIPE", str(beats.path)), "test_a.py": GOOD}))
    assert beats.start()
    out = p.communicate(timeout=60)[0]
    assert p.returncode == 1 and "失败：['test_b.py']" in out and "== test_a.py" in out and "到总时限或中断时仍没有跑完" in out, out
    assert where in out and beats.gone()


@pytest.mark.parametrize(("limit", "after"), [(600, 0), (8, 9)], ids=["while_running", "while_a_stuck_file_dumps_its_stack"])
def test_an_interrupted_run_leaves_no_process(tmp_path, beats, limit, after):
    """第二种情形：到时限后要等 300 秒让它打出堆栈，中断须让这段等待立即结束。"""
    start = time.monotonic()
    p = launch(entry(tmp_path / "x", {"test_b.py": STUBBORN.replace("PIPE", str(beats.path)), "test_a.py": GOOD}, limit, 300))
    assert beats.start()
    time.sleep(max(0, start + after - time.monotonic()))
    p.send_signal(signal.SIGINT)
    out = p.communicate(timeout=30)[0]
    assert p.returncode and "KeyboardInterrupt" in out, out
    assert beats.gone()


@pytest.mark.parametrize("how", ["interrupt_outermost", "kill_outermost", "outermost_limit", "kill_middle"])
def test_a_nested_run_stops_when_an_outer_layer_is_gone(tmp_path, beats, how):
    """内层的每一份另有进程组，外层停掉中间层时够不到它，须由它自己发现入口已不在。外层的正常文件照常通过，无关进程不受影响。"""
    inner = entry(tmp_path / "inner", {"test_b.py": STUBBORN.replace("PIPE", str(beats.path)), "test_a.py": GOOD}, 600)
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        p = launch(entry(tmp_path / "outer", {"test_n.py": NESTED.replace("INNER", str(inner)), "test_a.py": GOOD}, 12 if how == "outermost_limit" else 600))
        assert beats.start()
        if how == "interrupt_outermost":
            p.send_signal(signal.SIGINT)
        elif how == "kill_outermost":
            p.kill()
        elif how == "kill_middle":
            os.kill(int(Path(f"{inner}.pid").read_text()), signal.SIGKILL)
        assert beats.gone() if how != "outermost_limit" else True
        out = p.communicate(timeout=40)[0]
        assert p.returncode and beats.gone(), out
        assert how not in ("outermost_limit", "kill_middle") or "失败：['test_n.py']" in out and "== test_a.py" in out, out
        assert bystander.poll() is None
    finally:
        bystander.kill()
        bystander.wait()


@pytest.fixture
def spied(tmp_path, monkeypatch):
    """在本进程里跑入口。发信号时核对对象还没有被回收，返回（模块，启动过的进程，发过的信号）。"""
    tool, started, sent = load(), [], []
    (tmp_path / "tests").mkdir()
    (tmp_path / "src").mkdir()
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_tests.py", "3"])

    class Popen(subprocess.Popen):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            started.append(self)

    def checked(send):
        def signalled(pid, number):
            assert next(p for p in started if p.pid == pid).returncode is None, "已回收的编号"
            sent.append(number)  # 先记下：整组都已退出、只差回收时，macOS 的 killpg 会报错
            send(pid, number)

        return signalled

    monkeypatch.setattr(tool, "subprocess", SimpleNamespace(**vars(subprocess) | {"Popen": Popen}))
    monkeypatch.setattr(tool, "os", SimpleNamespace(**vars(os) | {"kill": checked(os.kill), "killpg": checked(os.killpg)}))
    return tool, started, sent


def interrupt_when(monkeypatch, tool, ready):
    """主线程在 ready(已提交数) 为真时于 submit 之后收到中断。"""

    class Pool(tool.ThreadPoolExecutor):
        submitted = 0

        def submit(self, *args):
            job = super().submit(*args)
            self.submitted += 1
            if ready(self.submitted):
                raise KeyboardInterrupt
            return job

    monkeypatch.setattr(tool, "ThreadPoolExecutor", Pool)


def test_an_interrupt_during_submission_does_not_wait_for_the_limit(tmp_path, monkeypatch, spied):
    tool, started, _ = spied
    for i in range(4):
        (tmp_path / f"tests/test_{i}.py").write_text(SLEEPS)
    interrupt_when(monkeypatch, tool, lambda n: n == 1)
    start = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        tool.main()
    assert time.monotonic() - start < 30 and len(started) <= 1 and all(p.returncode is not None for p in started)


def test_an_interrupt_right_after_a_process_starts_stops_it(tmp_path, monkeypatch, spied):
    """进程已创建、线程还没开始等它时中断。"""
    tool, started, _ = spied
    (tmp_path / "test_a.py").write_text(SLEEPS)
    start, popen = time.monotonic(), tool.subprocess.Popen
    monkeypatch.setattr(tool.subprocess, "Popen", lambda *a, **k: (popen(*a, **k), tool.CANCEL.set())[0])
    assert tool.run(tmp_path / "test_a.py", tmp_path, 0, 1, start + 600)[1:3] == (124, None)
    assert time.monotonic() - start < 30 and started[0].returncode == -signal.SIGKILL
    assert tool.run(tmp_path / "test_a.py", tmp_path, 0, 1, start + 600)[1:3] == (124, None) and len(started) == 1  # 中断后不再启动


@pytest.mark.parametrize("dumping", [False, True], ids=["while_others_exit", "while_dumping_stacks"])
def test_an_interrupt_stops_every_group(tmp_path, monkeypatch, spied, dumping):
    """两份卡住、六份正常。中断与正常退出重叠，或发生在发出 SIGABRT 之后的等待里；每份都已回收，且没有向回收过的编号发信号。"""
    tool, started, sent = spied
    for i in range(2):
        (tmp_path / f"tests/test_stuck{i}.py").write_text(SLEEPS)
    for i in range(6):
        (tmp_path / f"tests/test_ok{i}.py").write_text(GOOD)
    monkeypatch.setattr(tool, "DUMP_SECONDS", 300)
    monkeypatch.setattr(tool, "LIMIT_SECONDS", 15 if dumping else 600)

    def ready(submitted):
        until = time.monotonic() + 40
        while submitted == 8 and time.monotonic() < until and not (sent.count(signal.SIGABRT) == 2 if dumping else len(started) >= 5):
            time.sleep(0.01)
        return submitted == 8

    interrupt_when(monkeypatch, tool, ready)
    start = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        tool.main()
    assert time.monotonic() - start < 60 and len(started) >= 5 and all(p.returncode is not None for p in started)
    assert sent.count(signal.SIGKILL) >= 2 and sent.count(signal.SIGABRT) == (2 if dumping else 0)


def test_what_has_not_started_by_the_limit_is_a_failure(tmp_path):
    assert load().run(tmp_path / "test_a.py", tmp_path, 0, 1, 0.0)[1:3] == (124, None)
    assert not load().merge([(0.0, 124, None, "")])[3]


def test_the_limit_is_shorter_than_the_step_in_every_workflow():
    steps = 0
    for path in (TOOL.parents[1] / ".github/workflows").glob("*.yml"):
        for step in path.read_text().split("      - ")[1:]:
            if "tools/run_tests.py" in step:
                steps += 1
                assert int(step.split("timeout-minutes:")[1].split()[0]) * 60 >= load().LIMIT_SECONDS + 30, path.name
    assert steps == 2
