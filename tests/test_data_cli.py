"""数据入口的命令行，以及断网、无密钥、没有大模型与训练框架时的可用性。"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kqr.data.__main__ import main

ISOLATED = """
import socket, sys
class Refuse:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"anthropic", "openai", "google", "torch", "numpy", "pandas", "sklearn", "websockets", "cryptography"} or name.startswith(("kqr.ingest", "kqr.llm")):
            raise ImportError(f"本环境没有 {name}")
sys.meta_path.insert(0, Refuse())
def offline(*a, **k):
    raise OSError("断网")
socket.socket.connect = socket.create_connection = socket.getaddrinfo = offline
from kqr.data.__main__ import main
sys.exit(main(sys.argv[1:]))
"""


def isolated(*args):
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(Path(__file__).parents[1] / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-c", ISOLATED, *map(str, args)], env=env, capture_output=True, text=True)


@pytest.mark.parametrize("domain", ["btc15m", "weather_high", "nba_game"])
def test_each_domain_works_offline_without_keys_or_model_packages(tmp_path, domain):
    made = isolated("synthetic", domain, "--out", tmp_path / "x", "--size", 4)
    assert made.returncode == 0, made.stderr
    told = isolated("report", tmp_path / "x/dataset")
    assert told.returncode == 0, told.stderr
    r = json.loads(told.stdout)
    assert r["samples"] == r["selected"] + sum(r["excluded"].values()) and r["environment"] == "synthetic"
    assert all(sum(v.values()) == r["selected"] for v in r["features"].values())


def test_report_keeps_excluded_samples_in_the_denominator(tmp_path, capsys):
    assert main(["synthetic", "btc15m", "--out", str(tmp_path / "x")]) == 0
    capsys.readouterr()
    assert main(["report", str(tmp_path / "x/dataset")]) == 0
    r = json.loads(capsys.readouterr().out)
    assert (r["samples"], r["selected"], r["excluded"], r["groups"]) == (42, 35, {"not_listed": 7}, 6)
    assert r["features"]["distance"] == {"ok": 34, "strike_pending": 1}


def test_compare_exit_code_follows_the_content(tmp_path, capsys):
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):
        main(["synthetic", "nba_game", "--out", str(tmp_path / name), "--seed", str(seed)])
    sets = [str(tmp_path / n / "dataset") for n in "abc"]
    assert main(["compare", *sets[:2]]) == 0 and main(["compare", *sets[1:]]) == 1
    with pytest.raises(FileExistsError):
        main(["synthetic", "nba_game", "--out", str(tmp_path / "a")])


def test_report_follows_a_given_permission_register(tmp_path, capsys):
    main(["synthetic", "nba_game", "--out", str(tmp_path / "x")])
    given = {n: {"local_use": "allowed", "basis": "合成数据"} for n in ("contract", "fixture", "quote", "result")}
    path, ask = tmp_path / "licenses.json", ["report", str(tmp_path / "x/dataset"), "--licenses", str(tmp_path / "licenses.json")]
    path.write_text(json.dumps(given))
    assert main(ask) == 0
    path.write_text(json.dumps(given | {"quote": {"local_use": "denied"}}))
    with pytest.raises(PermissionError, match="quote"):
        main(ask)
