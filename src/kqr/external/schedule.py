"""天气定时采集。

每次 tick 由当前时刻与检查点算出到期任务，因此停机后重启自动续上：批次补到放弃时限为止，错过的观测时段不补，
留作缺口。到期与否只看本机时钟，可见时间一律取实际收到时刻。
"""

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from kqr.external import gfs, weather
from kqr.external.batches import plan_from_dict
from kqr.external.capture import ObjectClient, capture_batch, capture_text
from kqr.ingest.rest import RequestFailed, RequestRefused
from kqr.ingest.segments import SegmentStore

HOUR = 3600 * 10**9


@dataclass(frozen=True)
class WeatherConfig:
    hours: tuple[int, ...] = ()  # GFS 预报时效
    fields: tuple[tuple[str, str], ...] = (("TMP", "2 m above ground"),)
    first_try_h: float = 3.5  # 初始化后多久开始尝试
    give_up_h: float = 24.0  # 初始化后多久放弃
    stations: tuple[str, ...] = ()  # 观测站
    climate_locations: tuple[str, ...] = ()  # CLI 日报地点
    observation_interval_s: int = 300
    observation_max_age_s: int = 7200  # 观测超过此龄期即为陈旧。多数站每小时一报
    climate_interval_s: int = 900
    climate_lookback_h: float = 48.0
    poll_interval_s: int = 60

    def __post_init__(self):
        ok = (
            all(isinstance(h, int) and 0 <= h <= 384 for h in self.hours)
            and len(set(self.hours)) == len(self.hours)
            and (self.fields or not self.hours)
            and all(len(f) == 2 and all(isinstance(x, str) and x and ":" not in x for x in f) for f in self.fields)
            and all(re.fullmatch(r"[A-Z0-9]{3,8}", s) for s in (*self.stations, *self.climate_locations))
            and 0 <= self.first_try_h < self.give_up_h
            and self.observation_max_age_s > 0 and self.climate_lookback_h > 0
            and min(self.observation_interval_s, self.climate_interval_s, self.poll_interval_s) >= 60  # 公共服务，不高频请求
        )
        if not ok or not (self.hours or self.stations or self.climate_locations):
            raise ValueError("天气采集配置不合法或为空")

    @classmethod
    def from_dict(cls, d: dict) -> "WeatherConfig":
        """未知字段报错，避免拼写错误被静默忽略。"""
        d = {k: tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v for k, v in d.items()}
        try:
            return cls(**d)
        except TypeError as e:
            raise ValueError(f"天气采集配置不合法: {e}") from None


@dataclass
class WeatherSchedule:
    store: SegmentStore
    clients: dict[str, ObjectClient]
    config: WeatherConfig
    clock: Callable[[], int] = time.time_ns
    _marks: dict = field(default_factory=dict, init=False)

    def tick(self) -> None:
        """执行全部到期任务一次。单个任务失败留痕后继续，写盘失败则向外抛出并停采。"""
        now, self._marks = self.clock(), {}
        for s in self.config.stations:
            self._periodic(f"weather:obs:{s}", self.config.observation_interval_s, now, lambda s=s: self._observe(s))
        for c in self.config.climate_locations:
            self._periodic(f"weather:cli:{c}", self.config.climate_interval_s, now, lambda c=c: self._climate(c, now))
        if self.config.hours:
            for run in gfs.runs(now - int(self.config.give_up_h * HOUR) - 2 * gfs.CYCLE_H * HOUR, now):
                self._batch(run, now)
        if self._marks:
            self.store.seal(self._marks)

    def _event(self, job: str, event: str, reason: str = "") -> None:
        self.store.append({"kind": "schedule_event", "source": "weather", "job": job, "event": event, "reason": reason, "received_at_ns": self.clock()})

    def _periodic(self, job: str, interval_s: int, now: int, action: Callable[[], None]) -> None:
        slot = now // (interval_s * 10**9)
        if self.store.checkpoint(job) == slot:
            return
        try:
            action()
        except (RequestFailed, RequestRefused) as e:  # 重定向等拒绝同样只影响本任务
            return self._event(job, "failed", str(e))  # 本时段内下次 tick 再试
        self._marks[job] = slot

    def _observe(self, station: str) -> None:
        rec = capture_text(self.store, self.clients["nws"], weather.STATION_PATH.format(station), "timestamp", check=lambda raw, at: weather.observation(raw, station, at).problem)
        if rec is None or "problem" in rec:
            raise RequestFailed(f"观测不可用: {rec['problem'] if rec else '404'}")

    def _climate(self, location: str, now: int) -> None:
        """先列产品，再逐份留存还没有合格正文的。更正报告有新的编号，因此各版本都会保留。

        任一份缺失或不合格，本时段不算完成，下次 tick 重试；其余各份不受影响。
        """
        client = self.clients["nws"]
        listed = capture_text(self.store, client, weather.LISTING_PATH.format(location), check=lambda raw, at: "invalid" if weather.listing(raw) is None else None)
        if listed is None or "problem" in listed:
            raise RequestFailed("日报列表不可用")
        failed = []
        for product, issued in weather.recent(weather.listing(listed["raw"]), now, int(self.config.climate_lookback_h * HOUR)):
            key = f"nws_product/2:{product}"  # 早期版本的 nws_product: 未核对正文，不沿用
            if self.store.first_indexed(key) is not None:
                continue
            try:
                rec = capture_text(self.store, client, weather.PRODUCT_PATH.format(product), "issuanceTime", index=key,
                                   check=lambda raw, at, p=product, t=issued: weather.product_problem(raw, p, t, at))  # fmt: skip
                why = "404" if rec is None else rec.get("problem")
            except RequestFailed as e:
                why = str(e)
            if why:
                failed.append(product)
                self._event(f"weather:cli:{location}", "product_unavailable", f"{product}: {why}")
        if failed:
            raise RequestFailed(f"{len(failed)} 份日报正文不可用")

    def _batch(self, run: str, now: int) -> None:
        """索引齐全后写入清单，再取报文。已完整取得的输入记入检查点，下次只补其余。"""
        job, age = f"weather:gfs:{gfs.horizon(self.config.hours, self.config.fields)}:{run}", now - gfs.run_ns(run)
        state = self.store.checkpoint(job) or {"status": "open", "plan": None, "done": []}
        if state["status"] != "open" or age < self.config.first_try_h * HOUR:
            return
        client, done = self.clients["noaa_gfs"], set(state["done"])
        try:
            if age > self.config.give_up_h * HOUR:
                state["status"] = "expired"
                self._event(job, "expired", "没有清单" if state["plan"] is None else f"已取得 {len(done)} 个输入")
            else:
                if state["plan"] is None:
                    indexes = self._indexes(run)
                    if indexes is None:
                        return  # 尚未发布完
                    state["plan"] = gfs.plan(self.store.environment, run, self.config.hours, self.config.fields, indexes).as_dict()
                plan = plan_from_dict(state["plan"])
                capture_batch(self.store, client, plan, retrieval_mode="forward", done=done)
                if len(done) == len(plan.inputs):
                    state["status"] = "fetched"  # 是否同一版本、能否使用，由离线判定
        except (RequestFailed, RequestRefused) as e:
            self._event(job, "failed", str(e))
        except ValueError as e:  # 索引不合法，或与已登记的清单不同
            state["status"] = "rejected"
            self._event(job, "rejected", str(e))
        self._marks[job] = {**state, "done": sorted(done)}

    def _indexes(self, run: str) -> dict[int, str] | None:
        """先问最后一个时效，未发布就不必问其余。"""
        out = {}
        for h in sorted(self.config.hours, reverse=True):
            rec = capture_text(self.store, self.clients["noaa_gfs"], gfs.data_path(run, h) + ".idx")
            if rec is None:
                return None
            out[h] = rec["raw"]
        return out


def forever(schedule: WeatherSchedule, sleep: Callable[[float], None] = time.sleep, ticks: int | None = None) -> None:
    n = 0
    while ticks is None or n < ticks:
        n += 1
        schedule.tick()
        if ticks is None or n < ticks:
            sleep(schedule.config.poll_interval_s)
