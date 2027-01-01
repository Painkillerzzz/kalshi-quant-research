"""实验登记库：一张只追加的日志，每行摘要接上一行，事后改写可被发现。

运行分两步记录：begin 在运行之前，finish 在之后。崩溃或中途放弃的运行因此仍计入尝试次数。
盲测只能经 blind 进行：先记下已使用，再读取数据；返回值只有结论，具体数字写入封存目录。

能力边界：这里约束的是正常流程，不能阻止有文件权限的人绕过登记库直接读取数据或封存文件；
摘要链能发现改写与中段删除，截去末尾须靠对外引用过的 head() 才能发现。

给了锚点时，另一个文件记着唯一的末行摘要，登记库的末行与它相同才能使用。复制件与原件因此只有一份能继续，
继续的那份含有全部尝试；旧备份与空库都接不上。锚点须与登记库分开存放、不随之复制；两个文件一起复制或回退仍发现不了。
"""

import json
import os
import sqlite3
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from kqr.core.canonical import sha256
from kqr.research.experiment import BASE, Experiment, Trial, missing_evidence, required_scenarios
from kqr.research.splits import folds
from kqr.research.verdict import Terms, Verdict, judge, terms

SCHEMA = """
CREATE TABLE IF NOT EXISTS log(seq INTEGER PRIMARY KEY, kind TEXT NOT NULL, key TEXT NOT NULL, body TEXT NOT NULL, at_ns INTEGER NOT NULL, chain TEXT NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS log_once ON log(kind, key) WHERE kind != 'begin';
CREATE TRIGGER IF NOT EXISTS log_no_update BEFORE UPDATE ON log BEGIN SELECT RAISE(ABORT, '登记库只追加'); END;
CREATE TRIGGER IF NOT EXISTS log_no_delete BEFORE DELETE ON log BEGIN SELECT RAISE(ABORT, '登记库只追加'); END;
"""
ANCHOR = "CREATE TABLE IF NOT EXISTS anchor(one INTEGER PRIMARY KEY CHECK(one=1), head TEXT NOT NULL, pending TEXT); INSERT OR IGNORE INTO anchor VALUES(1, '', NULL);"
DAY = 86_400 * 10**9
OUTCOME_FIELDS = {"status": "started", "ledger_digest": None, "evidence": None, "metrics": None, "failure": None}


class BlindRefused(RuntimeError):
    pass


class StaleRegistry(RuntimeError):
    """登记库不是锚点所指的那一份：别的复制件已继续登记，或这是旧备份、空库。"""


@dataclass(frozen=True)
class Scored:
    """盲测一个情景的结果。`evidence` 为 evidence_names 所列的摘要，与指标一同封存，不对外返回。"""

    metrics: Mapping[str, str]
    evidence: Mapping[str, str]


@dataclass(frozen=True)
class Opening:
    """开发集在哪个登记库、哪条记录下开放，当时封着哪些时段。"""

    record: str  # 开放记录的链上摘要
    sealed: tuple[tuple[int, int], ...]


WAIT_S = 60  # 等另一个进程或另一份复制件写完的秒数，超过即报错，不会跳过核对


class Registry:
    def __init__(self, path: Path, *, sealed: Path, anchor: Path | None = None, clock: Callable[[], int] = time.time_ns):
        self._sealed, self._clock = Path(sealed), clock
        self._db = sqlite3.connect(path, isolation_level=None, timeout=WAIT_S)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript(SCHEMA)
        self._anchor = None
        try:
            if anchor is not None:
                self._anchor = sqlite3.connect(anchor, isolation_level=None, timeout=WAIT_S)
                self._anchor.execute("PRAGMA synchronous=FULL")
                self._anchor.executescript(ANCHOR)
                with self._write():
                    if self._get("anchored", "") is None:
                        if self.head():
                            raise StaleRegistry("登记库已有记录却从未接过锚点，无从知道此前有没有别的复制件")
                        self._append("anchored", "", {})
            elif self._get("anchored", "") is not None:
                raise StaleRegistry("登记库接有锚点，须一并给出")
        except BaseException:
            self._close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._close()

    def _close(self) -> None:
        self._db.close()
        if self._anchor is not None:
            self._anchor.close()

    # ---- 登记 ----

    def register(self, experiment: Experiment) -> str:
        key, p = experiment.experiment_id, experiment.power
        if p is not None and p.required_blocks < (need := terms(experiment, experiment.configurations).required_blocks):
            raise ValueError(f"样本量不足：按 {experiment.configurations} 个配置校正后至少需要 {need} 块")
        if experiment.scope.environment != "synthetic" and self._anchor is None:
            raise ValueError("非合成的实验须登记在接有锚点的登记库，否则复制登记库后的尝试会漏计")
        with self._write():
            if self._get("experiment", key) is not None:
                return key
            if experiment.supersedes is not None and self.experiment(experiment.supersedes).family_id != experiment.family_id:
                raise ValueError("修订不能更换研究族，否则尝试次数会被清零")
            for body in self._bodies("dev_open"):
                if body["environment"] == experiment.scope.environment and set(body["series"]) & set(experiment.scope.series) and _exposed(body, experiment.split.blind_start_ns, experiment.split.blind_end_ns):
                    raise ValueError("盲测段与已导出的开发集重叠，那段数据已经看过，不能再作盲测")
            self._append("experiment", key, experiment.as_dict())
        return key

    def experiment(self, experiment_id: str) -> Experiment:
        body = self._get("experiment", experiment_id)
        if body is None:
            raise ValueError("实验尚未登记")
        return Experiment.from_dict(body)

    # ---- 运行 ----

    def begin(self, trial: Trial) -> int:
        if trial.phase == "blind":
            raise BlindRefused("盲测只能经 blind 进行")
        with self._write():
            e = self._checked(trial)
            if not 0 <= trial.fold < len(folds(e.split)):
                raise ValueError("轮次不在登记的切分内")
            return self._append("begin", trial.experiment_id, trial.as_dict())

    def finish(self, attempt: int, trial: Trial) -> None:
        with self._write():
            row = self._db.execute("SELECT body FROM log WHERE seq=? AND kind='begin'", (attempt,)).fetchone()
            if row is None:
                raise ValueError("没有这次运行")
            if trial.status == "started" or replace(trial, **OUTCOME_FIELDS).as_dict() != json.loads(row[0]):
                raise ValueError("结果与开始时登记的配置不符")
            trial.check(self.experiment(trial.experiment_id))
            if self._get("finish", str(attempt)) is not None:
                raise ValueError("这次运行已结束")
            self._append("finish", str(attempt), trial.as_dict())

    def attempts(self, family_id: str) -> int:
        """族内实际试过多少种配置。换种子、换代码、换评估口径都算新的一次，轮次与压力情景不另算。"""
        with self._read():
            ids = {e.experiment_id for e in self._family(family_id)}
            return len({(t["experiment_id"], json.dumps(t["params"], sort_keys=True), t["seed"], t["code_commit"], t["protocol_digest"]) for t in self._bodies("begin") if t["experiment_id"] in ids})

    def multiplicity(self, family_id: str) -> int:
        """多重检验校正用的次数：实际尝试与登记网格总数取大。"""
        with self._read():
            return max(self.attempts(family_id), sum(e.configurations for e in self._family(family_id)))

    # ---- 开发集 ----

    def open_dev(self, experiment_id: str) -> "Opening":
        """记下该实验的滚动时段将作开发集导出，返回这条记录的身份，与其中不得读取的时段：同一环境同一系列上全部已登记实验的盲测段。

        此后登记的实验，盲测段不得落在已经导出过的时段内。
        """
        with self._write():
            e = self.experiment(experiment_id)
            sealed = self._blinds(e)
            if self._get("dev_open", experiment_id) is None:
                self._append("dev_open", experiment_id, {"environment": e.scope.environment, "series": list(e.scope.series), "start_ns": e.split.start_ns, "end_ns": e.split.blind_start_ns, "sealed": [list(x) for x in sealed]})
            return Opening(self._opened(experiment_id), sealed)

    def begin_dev(self, experiment_id: str, protocol_digest: str, opening: "Opening") -> int:
        """一批描述性运行开始。逐轮的运行另行登记，这里记整批是否得出了报告。

        开发集须是在本库开放的，封存范围也没有在它之外增加。别的库不知道哪些时段已经看过，也可能另有盲测段，不能代为登记。
        """
        with self._write():
            e, body = self.experiment(experiment_id), self._get("dev_open", experiment_id)
            if body is None or self._opened(experiment_id) != opening.record:
                raise ValueError("开发集不是在这个登记库里开放的，不能在此运行；请用冻结时的登记库，或在本库重新冻结")
            now = self._blinds(e)
            if not set(opening.sealed) <= set(now) or any(_exposed(body | {"sealed": opening.sealed}, *w) for w in now):
                raise ValueError("登记库现有的盲测段与冻结时的封存范围不符，不能运行")
            return self._append("dev_begin", str(len(self._bodies("dev_begin"))), {"experiment_id": experiment_id, "protocol_digest": protocol_digest, "opening": opening.record})

    def _blinds(self, e: Experiment) -> tuple[tuple[int, int], ...]:
        """同一环境、同一系列上全部已登记实验的盲测段。"""
        others = [x for x in map(Experiment.from_dict, self._bodies("experiment")) if x.scope.environment == e.scope.environment and set(x.scope.series) & set(e.scope.series)]
        return tuple(sorted({(x.split.blind_start_ns, x.split.blind_end_ns) for x in others}))

    def _opened(self, experiment_id: str) -> str | None:
        """开放记录在日志中的链上摘要。它含此前全部记录与写入时刻，所以认得出是哪个库的哪一条。"""
        row = self._db.execute("SELECT chain FROM log WHERE kind='dev_open' AND key=?", (experiment_id,)).fetchone()
        return row[0] if row else None

    def finish_dev(self, batch: int, attempts: Sequence[int], *, report_sha256: str | None = None, failure: str | None = None) -> None:
        if (report_sha256 is None) == (not failure):
            raise ValueError("须恰有报告摘要与失败原因之一")
        with self._write():
            if batch not in dict(self._numbered("dev_begin")) or self._get("dev_finish", str(batch)) is not None:
                raise ValueError("没有这批运行，或已结束")
            self._append("dev_finish", str(batch), {"attempts": list(attempts), "report_sha256": report_sha256, "failure": failure})

    def dev_runs(self, experiment_id: str) -> list[dict]:
        """各批的状态。有开始而没有结束的是 started：仍在运行，或中途被终止而没有报告。"""
        out = []
        with self._read():
            for seq, body in self._numbered("dev_begin"):
                if body["experiment_id"] == experiment_id:
                    done = self._get("dev_finish", str(seq))
                    out.append({"batch": seq, **body, "status": "started" if done is None else "failed" if done["failure"] else "completed", **(done or {})})
        return out

    # ---- 盲测 ----

    def blind(self, trial: Trial, evaluate: Callable[[Terms], Mapping[str, "Scored"]]) -> Verdict:
        """evaluate 在此函数记下“已使用”之后才被调用，应由它读取盲测数据，按给定次数校正，返回 情景 → Scored。
        证据与指标一同封存；缺证据的情景视为没有证据，不能晋级，否决标准仍然有效。

        校正次数与所需块数在开封的同一事务中按研究族全部尝试算定并写入日志，之后不再变化。
        """
        if trial.phase != "blind":
            raise BlindRefused("阶段须为盲测")
        with self._write():
            e = self._checked(trial)
            tests = self._test_batch(e, trial)
            prior = 0
            for used in map(self.experiment, (b["trial"]["experiment_id"] for b in self._bodies("blind_open"))):
                if used.split.blind_start_ns < e.split.blind_end_ns and e.split.blind_start_ns < used.split.blind_end_ns:
                    if used.family_id == e.family_id:
                        raise BlindRefused("该研究族在这段时间上的盲测已使用")
                    prior += bool(set(used.scope.series) & set(e.scope.series))
            fixed = terms(e, self.multiplicity(e.family_id))
            days = (e.split.blind_end_ns - e.split.blind_start_ns) // DAY
            if fixed.required_blocks is not None and days < fixed.required_blocks:
                raise BlindRefused(f"盲测段只有 {days} 天，少于所需的 {fixed.required_blocks} 块，开封必然证据不足；本次机会未使用")
            attempt = self._append("blind_open", trial.experiment_id, {"trial": trial.as_dict(), "terms": asdict(fixed), "tests": tests})
        # 异常信息可能带有数字，因此只写入封存文件，也不挂在抛出的异常上
        verdict, record = None, {}
        try:
            scored = dict(evaluate(fixed))
            metrics = {s: dict(x.metrics) for s, x in scored.items()}
            evidence = {s: dict(x.evidence) for s, x in scored.items()}
            record = {"metrics": metrics, "evidence": evidence}
            verdict = replace(_with_evidence(e, judge(e, metrics, attempts=fixed.attempts), evidence), prior_blind_uses=prior)
        except Exception as err:  # noqa: BLE001
            record["error"] = f"{type(err).__name__}: {err}"
        seal = self._seal(attempt, record)
        with self._write():
            self._append("blind_close", str(attempt), {"sealed_sha256": seal, "verdict": None if verdict is None else {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(verdict).items()}})
        if verdict is None:
            raise BlindRefused("盲测评估中断，本次机会已使用，详情见封存文件")
        return verdict

    def interrupted_blinds(self) -> tuple[tuple[Trial, Terms], ...]:
        """已开封但没有结论的盲测，连同开封时固定的条件。机会已用掉，这里只供查证。"""
        with self._read():
            rows = self._db.execute("SELECT body FROM log o WHERE kind='blind_open' AND NOT EXISTS (SELECT 1 FROM log c WHERE c.kind='blind_close' AND c.key=CAST(o.seq AS TEXT)) ORDER BY seq").fetchall()
        return tuple((Trial.from_dict(b["trial"]), Terms(**b["terms"])) for b in (json.loads(r[0]) for r in rows))

    def _seal(self, attempt: int, record: dict) -> str:
        self._sealed.mkdir(mode=0o700, parents=True, exist_ok=True)
        text = json.dumps(record, ensure_ascii=False, sort_keys=True, default=str)
        with os.fdopen(os.open(self._sealed / f"blind-{attempt}.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        return sha256(text)

    # ---- 核对 ----

    def head(self) -> str:
        """本地这一份的末行摘要，只供诊断：不核对锚点，别的复制件可能已继续登记。写进报告用 current_head。"""
        row = self._db.execute("SELECT chain FROM log ORDER BY seq DESC LIMIT 1").fetchone()
        return row[0] if row else ""

    def current_head(self) -> str:
        """供报告引用的末行摘要。在同一事务内核对本地链条完整、且与锚点一致；写进报告后，末尾被截去也能发现。"""
        with self._read():
            self.verify()
            return self.head()

    def standing(self, family_id: str) -> tuple[int, str]:
        """报告要引用的校正次数与末行摘要，取自同一时刻：分两次取时，别的连接可能在中间又登记了新的尝试。"""
        with self._read():
            return self.multiplicity(family_id), self.current_head()

    def verify(self) -> None:
        """只核对本地链条完整，不说明它是当前有效的那一份。"""
        prev = ""
        for i, (seq, kind, key, body, at_ns, chain) in enumerate(self._db.execute("SELECT * FROM log ORDER BY seq"), 1):
            if seq != i or chain != _chain(prev, seq, kind, key, body, at_ns):
                raise ValueError(f"第 {i} 行摘要链不符，登记库被改动过")
            prev = chain

    # ---- 内部 ----

    def _checked(self, trial: Trial) -> Experiment:
        e = self.experiment(trial.experiment_id)
        if trial.status != "started":
            raise ValueError("运行开始时状态须为 started")
        trial.check(e)
        return e

    def _test_batch(self, e: Experiment, trial: Trial) -> list[int]:
        """最近一批测试的运行编号。一批从第一轮的基准情景开始，每个必跑单元恰好一次且都已完成。

        只看最近一批：重跑后失败、未结束或只重跑一部分，都不能由更早的完成补齐，须整批重来。
        """
        same = [(seq, t) for seq, t in self._numbered("begin") if t["phase"] == "test" and all(t[k] == getattr(trial, k) for k in ("experiment_id", "params", "seed", "code_commit", "protocol_digest"))]
        units = [(f.index, s) for f in folds(e.split) for s in required_scenarios(e)]
        batch: list[tuple[int, tuple[int, str]]] = []
        for seq, t in same:
            unit = t["fold"], t["scenario"]
            if unit == units[0]:
                batch = []
            if unit in units:
                batch.append((seq, unit))
        completed = {seq for seq, _ in batch if (r := self._get("finish", str(seq))) and r["status"] == "completed"}
        for unit in units:
            runs = [seq for seq, u in batch if u == unit]
            if len(runs) != 1 or runs[0] not in completed:
                raise BlindRefused(f"同一参数、种子、代码与评估口径的最近一批测试须含全部轮次与必跑情景，各恰好一次且已完成；第 {unit[0]} 轮 {unit[1]} 不符。须从头完整重跑，本次机会未使用")
        return [seq for seq, _ in batch]

    def _numbered(self, kind: str) -> list[tuple[int, dict]]:
        return [(r[0], json.loads(r[1])) for r in self._db.execute("SELECT seq, body FROM log WHERE kind=? ORDER BY seq", (kind,))]

    def _family(self, family_id: str) -> list[Experiment]:
        return [Experiment.from_dict(b) for b in self._bodies("experiment") if b["family_id"] == family_id]

    def _bodies(self, kind: str) -> list[dict]:
        return [json.loads(r[0]) for r in self._db.execute("SELECT body FROM log WHERE kind=? ORDER BY seq", (kind,))]

    def _get(self, kind: str, key: str) -> dict | None:
        row = self._db.execute("SELECT body FROM log WHERE kind=? AND key=?", (kind, key)).fetchone()
        return json.loads(row[0]) if row else None

    def _write(self):
        return _Transaction(self)

    def _read(self):
        """核对与读取在同一事务内。已在事务中的不另开。"""
        return nullcontext() if self._db.in_transaction else self._write()

    def _current(self) -> None:
        """在事务内调用。末行须与锚点相同；上次写到一半的，先按锚点留下的内容补完。

        没有锚点的连接每次都重新确认：打开之后别人可能已接上锚点，旧版本的库里也可能有非合成的实验。
        """
        if self._anchor is None:
            if self._get("anchored", "") is not None:
                raise StaleRegistry("登记库已接上锚点，这个连接是此前不带锚点打开的，须连同锚点重新打开")
            if any(b["scope"]["environment"] != "synthetic" for b in self._bodies("experiment")):
                raise ValueError("登记库含非合成的实验却没有锚点，无从知道尝试是否已漏计，不能再用；须在接有锚点的登记库重新登记")
            return
        head, pending = self._anchor.execute("SELECT head, pending FROM anchor").fetchone()
        if pending is not None:
            rows = json.loads(pending)
            if self.head() == head:
                self._db.executemany("INSERT INTO log VALUES(?,?,?,?,?,?)", rows)
            head = rows[-1][-1]
        if self.head() != head:
            raise StaleRegistry("登记库的末行与锚点不符：别的复制件已继续登记，或这是旧备份、空库")

    def _append(self, kind: str, key: str, body: dict) -> int:
        seq = self._db.execute("SELECT coalesce(max(seq), 0) + 1 FROM log").fetchone()[0]
        text, now = json.dumps(body, ensure_ascii=False, sort_keys=True), self._clock()
        self._db.execute("INSERT INTO log VALUES(?,?,?,?,?,?)", (seq, kind, key, text, now, _chain(self.head(), seq, kind, key, text, now)))
        return seq


class _Transaction:
    """先取写锁再读状态，两个进程不会各自读到旧状态后都写入。

    登记库的写锁管不到它的复制件，所以接有锚点时另取锚点的写锁，从核对末行一直持有到待写内容落盘，复制件之间因此也排成先后。
    随后分三步：锚点记下旧末行与将写入的各行，登记库提交，锚点改记新末行。停在任一步都能由下一次打开补完，不丢也不重。
    """

    def __init__(self, registry: Registry):
        self._r, self._db = registry, registry._db

    def __enter__(self):
        self._db.execute("BEGIN IMMEDIATE")
        anchor = self._r._anchor
        try:
            if anchor is not None:
                anchor.execute("BEGIN IMMEDIATE")
            self._r._current()
            _step("checked")
            if anchor is not None:
                self._start = anchor.execute("SELECT head, pending FROM anchor").fetchone()
        except BaseException:
            self._undo()
            raise

    def __exit__(self, kind, *_):
        if kind:
            self._undo()
            return
        if self._r._anchor is None:
            self._db.execute("COMMIT")
            return
        anchor = self._r._anchor
        try:
            since = self._db.execute("SELECT seq FROM log WHERE chain=?", (self._start[0],)).fetchone()
            if self._start[0] and since is None:
                raise StaleRegistry("登记库里查不到锚点的末行，不能判断哪些是新增")
            rows = self._db.execute("SELECT * FROM log WHERE seq > ? ORDER BY seq", since or (0,)).fetchall()
            if rows:
                done = anchor.execute("UPDATE anchor SET head=?, pending=? WHERE head=? AND pending IS ?", (self._start[0], json.dumps(rows, ensure_ascii=False), *self._start)).rowcount
                if done != 1:
                    raise StaleRegistry("别的复制件已继续登记，这一份不能再用")
            anchor.execute("COMMIT")
        except BaseException:
            self._undo()
            raise
        if not rows:
            self._db.execute("COMMIT")
            return
        _step("before_commit")
        self._db.execute("COMMIT")
        _step("before_confirm")
        anchor.execute("UPDATE anchor SET head=?, pending=NULL WHERE head=? AND pending=?", (rows[-1][-1], self._start[0], json.dumps(rows, ensure_ascii=False)))

    def _undo(self) -> None:
        for db in (self._db, self._r._anchor):
            if db is not None and db.in_transaction:
                db.execute("ROLLBACK")


def _step(name: str) -> None:
    """用例在此模拟进程中止。"""


def _with_evidence(e: Experiment, verdict: Verdict, evidence: Mapping[str, Mapping[str, str]]) -> Verdict:
    missing = tuple(f"{n}@{s}" for s in required_scenarios(e) for n in missing_evidence(e, s, evidence.get(s, {})))
    if not missing:
        return verdict
    rejected = verdict.outcome == "rejected"
    return replace(verdict, outcome="rejected" if rejected else "insufficient_evidence", missing=(*verdict.missing, *missing))


def _exposed(body: dict, start_ns: int, end_ns: int) -> bool:
    """[start_ns, end_ns) 是否有一部分已经导出过。导出时就封着的部分没有读取，不算。"""
    at, end = max(start_ns, body["start_ns"]), min(end_ns, body["end_ns"])
    for low, high in sorted(map(tuple, body["sealed"])):
        if low <= at:
            at = max(at, high)
    return at < end


def _chain(prev: str, seq: int, kind: str, key: str, body: str, at_ns: int) -> str:
    return sha256(json.dumps([prev, seq, kind, key, body, at_ns], ensure_ascii=False))
