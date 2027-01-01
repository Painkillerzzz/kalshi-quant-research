#!/usr/bin/env bash
# 模型接入的离线检查：装可选依赖后断网、清空环境变量运行。材料不全、缺依赖、有跳过或能联网都算失败。用法: bash tools/check_ml.sh <Python 3.13>
# 仅限 Linux。常规检查不装可选依赖，这些用例在那里显示为跳过，不能当作通过。
set -euo pipefail
cd "$(dirname "$0")/.."
# 一件都没有才是尚未接入。有任一件而缺别的，是误删或改名，算失败，不能当作没有接入
# 每组用例逐个点名：只凭通配，整组删掉一组仍会通过。改名或增减用例组时同步改这里
groups=(demo modules predictions sequences tabular torch) missing=()
for part in src/kqr/learn/__main__.py tests/learn_samples.py "${groups[@]/#/tests/test_learn_}" requirements-ml.txt; do
  case "$part" in tests/test_learn_*) part+=.py ;; esac
  [ -e "$part" ] || missing+=("$part")
done
if [ "${#missing[@]}" = 9 ] && ! compgen -G 'tests/test_learn_*.py' > /dev/null; then echo "没有模型入口、专属用例与依赖清单，模型接入尚未合入，本次不检查"; exit 0; fi
if [ "${#missing[@]}" != 0 ]; then echo "模型接入的材料不完整，缺: ${missing[*]}" >&2; exit 1; fi
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
"$1" -m venv "$work/venv"; py="$work/venv/bin/python"
"$py" -VV
"$py" -m pip install -q --require-hashes -r requirements-ml.txt
# 新的网络命名空间里没有任何可用网卡；进入后换回当前用户，不以 root 跑测试
sudo=(); [ "$(id -u)" = 0 ] || sudo=(sudo)
offline() { "${sudo[@]}" unshare --net -- setpriv --reuid="$(id -u)" --regid="$(id -g)" --clear-groups env -i PATH=/usr/bin:/bin HOME="$work" LANG=C.UTF-8 PYTHONPATH=src KQR_REQUIRE_ML=1 "$py" "$@"; }
offline - <<'P'
import socket
assert {n for _, n in socket.if_nameindex()} <= {"lo"}, "仍有网卡"
try:
    socket.create_connection(("1.1.1.1", 443), timeout=5)
except OSError as e:
    print("已断网:", e)
else:
    raise SystemExit("仍能联网，检查无效")
P
offline -m pytest -q --junitxml="$work/tests.xml" tests/test_learn_*.py
"$py" - "$work/tests.xml" <<'P'
import sys, xml.etree.ElementTree as E
n = {k: sum(int(s.get(k, 0)) for s in E.parse(sys.argv[1]).iter("testsuite")) for k in ("tests", "skipped", "failures", "errors")}
print("模型接入用例:", n)
sys.exit(n["tests"] == 0 or n["skipped"] + n["failures"] + n["errors"] > 0)
P
for path in table deep; do offline -m kqr.learn --domain weather_high --path "$path" --out "$work/$path"; done
