# 录制机器部署

适用于一台常驻的 Linux 主机或 Apple 芯片的 Mac。云端开发容器不能用于录制：不支持 WebSocket，且会被回收。

录制程序只读：只请求公开目录与盘口，只发送行情订阅命令，没有下单能力。启动时先核对密钥权限，不是恰好 `read` 就拒绝运行。

## 选哪种机器

| | 常驻 Linux | Mac |
|---|---|---|
| 睡眠 | 无 | 程序运行时阻止空闲睡眠；**合盖仍会睡眠**，笔记本须开盖并接电源 |
| 重启后自动恢复 | 是 | 登录后才恢复；开启 FileVault 时须人工登录 |
| 断电时的落盘保证 | `fsync` | `F_FULLFSYNC`，程序已自动使用 |
| 适合 | 24 小时试录与长期录制 | 开盖接电的试录；长期录制以台式机为宜 |

睡眠、断网、重启期间的行情无法补回，报告会如实列为缺口。Intel 芯片的 Mac 没有现成的 `cryptography` 安装包，不在支持范围。

## 1. 安装

需要 Python 3.13 与 git。Mac 可用 `brew install python@3.13`。

```bash
git clone https://github.com/Painkillerzzz/kalshi-quant-research.git ~/kqr && cd ~/kqr
git checkout <PM 已放行的完整提交>   # 不直接跟随分支，避免录制机跑到未审核的版本
python3.13 -m venv .venv && .venv/bin/pip install --require-hashes -r requirements.txt
```

本机时钟须自动校时，误差超过 30 秒时交易所会拒绝签名。

## 2. 放置密钥

在 Kalshi 账户的 API 密钥页面新建一把**只含 `read` 权限**的密钥。接口在不指定权限时默认同时授予 `write`，所以必须明确只选读取；已有的读写密钥不能用，须另建。

密钥只放在这台机器上。不要发到聊天、邮件或网盘，也不要放进代码仓库。Mac 上不要放在“桌面”“文稿”，它们可能同步到 iCloud。

```bash
mkdir -m 700 ~/.kqr-key
install -m 600 <下载的私钥文件> ~/.kqr-key/private_key.pem && rm <下载的私钥文件>
(umask 077; cat > ~/.kqr-key/key_id)   # 粘贴密钥标识，回车，再按 Ctrl-D
```

目录须为 700，文件须为 600，否则程序拒绝读取。支持 Ed25519 与 2048 位以上的 RSA，不支持带口令的私钥。

## 3. 配置与自检

示例见 [examples/live.json](../examples/live.json)，复制到仓库之外再改。`series` 为要录制的系列，`copies` 为每个事件的冗余连接数，`min_free_gb`（默认 15）为磁盘剩余的提醒线，低于它每小时提醒一次，不停止录制。`pending_mb`（默认 512）是内存中待写内容的门槛，见第 5 节；磁盘常常变慢而内存充足的机器可以调大。

```bash
mkdir -m 700 ~/kqr-data && cp examples/live.json ~/kqr-data/live.json
PYTHONPATH=src .venv/bin/python -m kqr.ingest.live --environment prod \
  --config ~/kqr-data/live.json --key-dir ~/.kqr-key --data-dir ~/kqr-data/market --check
```

数据目录只许所有者进入：程序新建时为 700，早期版本留下的宽松目录会在启动时自动收紧。路径指向已有的非空目录时，先认清是本系统的目录（子目录与文件类型都对、没有链接、属于当前用户），认不出就拒绝启动，不论它的权限宽窄，也不改动任何内容。目录里若另有别的文件，不碰。日志、配置与备份也放在 700 的目录里。

依次显示“密钥权限：恰为 read”“行情连接：握手成功”与各系列此刻应录的数量，即可开始。自检不写任何数据。输出不含密钥，可以转述。

## 4. 常驻运行

**一个数据目录只有一个录制进程。** 启动时先对目录加操作系统的独占锁，拿不到即以非零退出，不连接行情，也不写入；锁随进程结束释放，被强杀后无须手工清理。锁只管同一目录：两份配置指向不同目录时都会录，重复占用连接，不会互相干扰，也不能合并成一份报告。因此每套录制只装一个服务，升级时先停旧版再起新版；目录须在本机磁盘，不要放在网络盘上，那里的锁不一定可靠。

### Linux（systemd 用户服务）

写入 `~/.config/systemd/user/kqr-live.service`：

```ini
[Unit]
After=network-online.target
StartLimitIntervalSec=0

[Service]
WorkingDirectory=%h/kqr
Environment=PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
ExecStart=%h/kqr/.venv/bin/python -m kqr.ingest.live --environment prod --config %h/kqr-data/live.json --key-dir %h/.kqr-key --data-dir %h/kqr-data/market
UMask=0077
Restart=on-failure
RestartSec=60
TimeoutStopSec=60

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload && systemctl --user enable --now kqr-live
loginctl enable-linger          # 退出登录后继续运行
journalctl --user -u kqr-live -f
systemctl --user stop kqr-live  # 正常停止，会封段
```

### Mac（launchd）

写入 `~/Library/LaunchAgents/local.kqr.live.plist`，launchd 不识别 `~`，因此用占位路径，由下面的 `sed` 换成实际目录：

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>local.kqr.live</string>
  <key>WorkingDirectory</key><string>/Users/USER/kqr</string>
  <key>EnvironmentVariables</key><dict><key>PYTHONPATH</key><string>src</string><key>PYTHONDONTWRITEBYTECODE</key><string>1</string></dict>
  <key>ProgramArguments</key><array>
    <string>/Users/USER/kqr/.venv/bin/python</string><string>-m</string><string>kqr.ingest.live</string>
    <string>--environment</string><string>prod</string>
    <string>--config</string><string>/Users/USER/kqr-data/live.json</string>
    <string>--key-dir</string><string>/Users/USER/.kqr-key</string>
    <string>--data-dir</string><string>/Users/USER/kqr-data/market</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>Umask</key><integer>63</integer>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ThrottleInterval</key><integer>60</integer>
  <key>ExitTimeOut</key><integer>60</integer>
  <key>ProcessType</key><string>Interactive</string>
  <key>StandardOutPath</key><string>/Users/USER/kqr-data/live.log</string>
  <key>StandardErrorPath</key><string>/Users/USER/kqr-data/live.log</string>
</dict></plist>
```

```bash
sed -i '' "s#/Users/USER#$HOME#g" ~/Library/LaunchAgents/local.kqr.live.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.kqr.live.plist
tail -f ~/kqr-data/live.log
launchctl bootout gui/$(id -u)/local.kqr.live   # 正常停止，会封段
```

`ProcessType` 设为 `Interactive`，避免系统把后台任务降速。

### 容器（没有 systemd）

让容器的进程管理器运行同一条命令，非零退出后隔 60 秒重启，停止时发 `SIGTERM` 并至少等 60 秒。磁盘慢而仍有进展时会一直等到全部落盘：积压逐块写出，每块至多约 1 MB，每写出 8 MB 至少刷盘一次，单条很大的记录之内也一样，每完成一步都算进展。一次刷盘至多约 9 MB，30 秒内能完成的（约 0.3 MB/s 以上）不会被误判为卡死。连续 30 秒没有任何进展则放弃，以非零退出并说明有记录未确认落盘，下次启动照常接管，其后是缺口。容器没有持久卷时，重建容器会丢失全部数据，须把备份定期送到容器之外。

停止所需时间取决于积压：约为待写内容（排队的、正在写的，加上已写出而未刷盘的至多约 9 MB）除以磁盘当时的写入速度，没有固定上限。进程管理器的停止期限因此不宜短，建议 10 分钟；平时积压不到一秒，几秒内即退出。到期被强杀的，丢失的只是尚未落盘的部分，即上述三项（队列的门槛见 `pending_mb`），已落盘的不受影响。重启后能识别：未封的段接管到最后一条完整记录，该连接没有关闭记录，质量报告自最后一条落盘的连续帧起记为缺口，直到新快照；若当时正有积压告警，自最早一条未落盘的记录起都不认证。

## 5. 运行中

日志只在有事时出现，每行一个 JSON：

| `alert` | 含义 | 处理 |
|---|---|---|
| `capture_interrupted` / `capture_resumed` | 一路连续 5 次未恢复；之后恢复 | 持续不恢复时查网络 |
| `capture_stopped` | 一路停采，其余继续；默认 5 分钟后重试 | 按 `reason` 处理。401、403 先查密钥是否被撤销、时钟是否准确 |
| `coverage_lost` / `coverage_restored` | 某些市场的全部冗余连接同时没有盘口 1 秒以上（刚开始录的市场宽限 20 秒）；之后恢复，附时长 | 其间是真实缺口，同样写入段内。冗余两路常一起断开，说明原因在本机或网络：查磁盘、处理器与网络。只断一路不提示 |
| `discovery_failed` / `discovery_recovered` | 目录查询失败（每 10 分钟至多提示一次）；之后恢复 | 现有各路录到原定收盘。持续出现时查网络；期间不会接上新合约 |
| `write_backlogged` / `write_caught_up` | 最早一条未落盘的记录等了 5 秒以上；之后降到 1 秒以内 | 接收照常。未落盘的部分在进程中断时会丢失，因此先查磁盘占用，不要强杀进程；正常停止会等全部落盘 |
| `receive_paused` / `receive_continued` | 待写内容达到 `pending_mb`，暂停读取；之后恢复 | 其间到达的行情收到时刻偏晚，停得久连接会断开。立即处理磁盘 |
| `receive_stalled` | 接收循环停顿 5 秒以上 | 其间到达的行情收到时刻偏晚。查处理器与内存 |
| `discovery_shrunk` | 目录少了尚未收盘的市场 | 照常录到原定收盘，一般不用处理 |
| `discovery_conflict` | 一次目录把同一市场列出两次，时间或归组不同 | 按最早开盘与最晚收盘继续录制，一般不用处理；反复出现时检查目录查询 |
| `markets_degraded` / `snapshot_recovered` | 部分市场没有快照，记为缺口；之后恢复 | 自动重试，间隔逐次加倍，至多 10 分钟。其余市场不受影响 |
| `channel_degraded` / `channel_recovered` | 成交频道未能订阅；之后恢复 | 同上，盘口不受影响 |
| `disk_low` | 磁盘剩余低于提醒线，录制继续 | 尽快清理 |
| `disk_full` | 空间、配额或 inode 用尽，录制中断，每小时提醒一次 | 立即清理，不必重启。已落盘的数据不受影响，中断期间是缺口 |
| `disk_recovered` / `feed_recovered` | 中断前的数据已核对、新记录已落盘；随后重新收到盘口快照 | 两条都出现才算完全恢复 |
| `compaction_failed` / `compactor_restarted` / `compactor_unavailable` | 某段未能压缩，原文保留；或压缩进程退出后重启、未能启动（自动重试，间隔逐次加倍，见 [G1 验收计划](g1-acceptance.md)） | 录制不受影响。反复出现时查磁盘空间与原因 |
| 进程退出（`录制中止`） | 磁盘损坏、清单损坏或权限失效等，与剩余空间多少无关 | 看原因 |

上面三行的提示同一种至多每 10 分钟一次，持续期间重复提醒；每次的起止都写入段内：`storage_event` 记录，`event` 为 `write_backlog`（`state` 为 `started` 或 `ended`，附最长等待与最大积压字节数）或 `receive_stalled`（停顿 1 秒以上即记，附时长；按 0.25 秒一次的节拍测，至多少计 0.25 秒）。

暂停读取逐路留痕：`ws_event` 记录，`event` 为 `receive_paused`，带连接标识。停读的那一刻即写 `started`；恢复读取后发一条 `list_subscriptions`，读到它的回复时写 `ended`，附时长：回复与行情同在一条有序的数据流里，读到它即证明停读期间积下的内容都已读完。没有回复则一直不写，到期再问。再短的暂停也有起止。中途断开、取消或进程中断的没有 `ended`，该路自起点到连接结束都不能当作及时接收。提示则按各路合并：首路停读时提示，末路恢复后才提示恢复。

连接关闭记为 `ws_close`，`reason` 分三类，不能都当作网络问题：

- 连接被对方关闭或中断：`closed_` 加关闭代码；没有收到关闭帧的（多为网络异常）为 `closed_abnormal`。对方附有说明的另存 `close_text`，这是外部文本，只照录，不据此判断，也不要原样写进公开的问题报告。
- 本机主动取消，如收盘后结束或正常停止录制：`cancelled`。
- 本机按协议规则结束，如订阅超时、被拒、始终没有快照或订阅已终止：记下该规则的名称，如 `subscription_ended`、`snapshot_timeout`。

1008 的含义与判别见 [协议冻结](kalshi-protocol.md) 第 4.3 节。早于此规则的录制没有 `close_text`。

全市场的生命周期消息不能按市场过滤，每份副本只用一条专门的连接收一份，标识为 `lifecycle#a`、`lifecycle#b`，不再由每条盘口连接各收一整份。原帧照录，仍是 `ws_frame`；该连接的打开、关闭与事件记为 `feed_open`、`feed_close`、`feed_event`，不算一路盘口。其中某个市场已有结论的消息转记到录它的每一路，见 [数据契约](data-contracts.md) 第 10 节。它断开、被拒或停采时只提示并重试，盘口不受影响；其间的消息会缺，`copies` 大于 1 时由另一份补上。

目录每轮都留痕。每次完整取回，末尾写一条 `discovery_checked`：首页请求与末页收到时刻、页数、市场集合与定义的摘要，以及所依据原页的采集序号。有变化时先保存全部原页（附各自的请求与收到时刻）再写它，`saved` 为真；没有变化时沿用更早的原页。条数分开给出：`rows` 为各页行数之和，`markets` 为不重复的市场数；同一市场列出两次而状态、时间或定义不同的，列入 `conflicts`，其内容不确定：时间或归组有冲突的，按最早开盘与最晚收盘录制，并计入此前采用的时间，不因此提前停录；下一次没有冲突的目录照常取代它。定义已变而因限频暂未另存的，`terms_sha256` 与 `kept_terms_sha256` 不同：名单仍成立，但不能用旧定义证明当时的规则。查询失败写 `discovery_failed`：请求时刻、原因与 `raw_kept`（为假，说明没有留下原文）。

恢复逐系列判断：失败或跳过之后，首条 `discovery_checked` 的 `received_at_ns`（末页收到时刻）是最早的恢复点，且它所指的原页须都在、游标首尾相接直到末页。单凭首页、或写到一半中断而没有这一条的，都不算恢复。目录分页本身可能遗漏市场，所以这一条只证明当时查过并得到这份名单，不证明名单没有遗漏。它也不证明已经采用：跳过的区间要有 `discovery_skipped` 的 `ended` 才算结束；而 `ended` 之后还要建立连接，行情是否恢复只看各路自己的记录。因此事后能分清“没有变化”“没有查到”与“待写内容过多而跳过”。

`pending_mb` 是暂停读取的门槛，不是进程内存的硬上限。暂停期间不丢弃、不停止，停止信号与写盘失败仍立即响应；降到门槛的一半才恢复读取。其间不再发起盘口抽检；取回的目录既不留存也不采用，现有各路照常录到已知的收盘，跳过的起止按系列记为 `discovery_skipped`：其间查询失败同样算跳过，开始时写首次的请求时刻与原因，积压期间的失败次数（含首次）与最后原因在结束时由 `failures`、`last_reason` 给出，积压已降而仍失败的不计入，另见 `discovery_failed`；直到有一次完整取回、留存并采用才写 `ended`，中断的没有 `ended`，缺口一直开着，其间新上市的合约从恢复后的下一轮起才录。若待写内容仍比门槛多出约 256 MB（同为软限，单条大帧可以跨过），说明有来源没有停下，录制报错退出，不无限占用内存。

每条连接在内存里只记最近 2 万帧的键，用来认出原样重送与矛盾的帧；更早的只记各订阅的最大序号，再来时按矛盾处理，盘口作废并重取快照。各市场的判定、隔离与历史区间也各有上限，超出的只是不留在内存，原帧都已落盘，由离线重算给出完整结果。因此内存随连接数增长，不随录制时长增长：合成数据下 32 路写满缓存约 370 MB，其中含模拟服务端。Python 释放的内存未必还给系统，换约后不回落不等于泄漏。

全部连接由一个进程接收，行情高峰时每帧的处理时间决定收到时刻是否准确。因此不向服务端申请消息压缩（省去逐帧解压，流量相应增大），每帧只解析一次，平稳时一次读多帧，收到首帧后至多 0.05 秒检查一次各项期限，其后不再有帧也一样；一直没有帧时每 0.2 秒检查一次。处理单帧或事件循环停顿所需的时间另计，不是硬上限。封段时不逐行解析：清单内容与摘要随写入累计，封段只读回求摘要并与之核对，不符的移入 `damaged/`、停止录制，重启后记为缺口，不当作正常数据；否则写盘线程的纯 Python 计算会与接收抢解释器锁，每次封段都让接收停顿。满载吞吐与最长停顿用 `tools/bench_receive.py` 测。

录制期间全部提示由一个固定线程写出，查剩余空间与启动压缩进程也不在接收循环里，因此日志或数据所在的磁盘卡住都不影响收到时刻。

日志与数据同在一块写满的磁盘上时，写不出的提示会留在内存里，有空间后按次序补写（至多 500 条，超出时舍弃较早的，恢复后以 `notices_dropped` 报出条数）。日志的读取方卡住也一样：写不动就放下，不等待，录制照常。

日志只写到本机，目前不会主动推送提醒，试录期间须有人定时查看。

已封段由录制程序自动启动的低优先级进程压缩成 `.jsonl.xz`，不影响内容与校验。此后不能换回压缩功能之前的版本。也不要用其他工具压缩、改名或移动数据目录里的文件，否则程序会判定缺段。

天气采集不需要密钥，作为另一个服务运行，数据目录必须分开，命令见 [README](../README.md)。

备份可在录制期间进行，目标应在另一块磁盘：

```bash
PYTHONPATH=src .venv/bin/python -c "import sys; from pathlib import Path; from kqr.ingest.backup import backup; backup(Path(sys.argv[1]), Path(sys.argv[2]))" ~/kqr-data/market <备份目录>
```

原始数据只留在所有者控制的机器上，不上传仓库，不转交第三方。录制期间最好不要用同一账户交易：账户自己的订单引起盘口变化时，交易所会在推送中附带订单标识，它会随原文落盘。
