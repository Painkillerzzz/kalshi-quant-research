#!/usr/bin/env bash
# 模型接入的离线检查：装可选依赖后断网、清空环境变量运行。材料不全、缺依赖、有跳过或能联网都算失败。用法: bash tools/check_ml.sh <Python 3.13>
# 仅限 Linux。常规检查不装可选依赖，这些用例在那里显示为跳过，不能当作通过。
set -euo pipefail
cd "$(dirname "$0")/.."
# 模型已接入（#120），缺任何一件都是误删或改名，算失败；全部删掉也一样
# 每组用例逐个点名：只凭通配，整组删掉一组仍会通过。改名或增减用例组时同步改这里
groups=(btc15m columns demo launch modules predictions sequences store tabular torch) missing=()
for part in src/kqr/learn/__main__.py tests/learn_samples.py "${groups[@]/#/tests/test_learn_}" requirements-ml.txt; do
  case "$part" in tests/test_learn_*) part+=.py ;; esac
  [ -e "$part" ] || missing+=("$part")
done
if [ "${#missing[@]}" != 0 ]; then echo "模型接入的材料不完整，缺: ${missing[*]}" >&2; exit 1; fi
# 反过来也要核对：未登记的文件若为空或收集不到用例，报告里不会出现它
for f in tests/test_learn_*.py; do
  known=; for g in "${groups[@]}"; do [ "$f" != "tests/test_learn_$g.py" ] || known=1; done
  # 变量名须加花括号：macOS 自带的 bash 3.2 会把紧随其后的中文首字节并入变量名
  [ -n "$known" ] || { echo "未登记的模型用例文件: ${f}，请加入本脚本的 groups" >&2; exit 1; }
done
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
# 退出码 5 是一项都没收集到，仍由下一行逐组报告；其余非零直接失败
offline -m pytest -q --junitxml="$work/tests.xml" tests/test_learn_*.py || [ $? = 5 ]
"$py" tools/ml_report.py "$work/tests.xml" "${groups[@]}"
for path in table deep; do offline -m kqr.learn --domain weather_high --path "$path" --out "$work/$path"; done
