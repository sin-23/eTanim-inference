import datetime as dt, json, os
import numpy as np
from conftest import grp, FakeClient, MIN, DAY
from etanim_inference.service import Service
from etanim_inference.scheduler import Scheduler
from etanim_inference.store import Store
from etanim_inference.models import Det
from etanim_inference.dailylog import DailyLog

T = int(dt.datetime(2027, 1, 10, 3, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
FR = np.full((10, 10, 3), 100, np.uint8)


class Clock:
    def __init__(self, now): self.now = now
    def now_ms(self): return self.now
    def sleep_until(self, ms): assert ms >= self.now; self.now = ms


class Reader:
    def __init__(self, bad=()): self.bad, self.log = set(bad), []
    def read_burst(self, cam):
        self.log.append(cam)
        return None if cam in self.bad else [FR] * 5


class Pipe:
    def __init__(self, log, dets=None): self.log, self.dets = log, dets or []
    def process_frame(self, frame):
        self.log.append("infer"); return list(self.dets)


class Arch:
    def __init__(self, log): self.log = log
    def save(self, cam, frame, ms, idx): self.log.append("save"); return "/a/%s_%d.jpg" % (cam, idx)


def det(box=(123, 456, 223, 556)):
    return Det("tomato", 0.9, box, {"underripe": 0.8, "ripe": 0.2, "damaged": 0.0})


def make(tmp_path, clock=None, bad=(), dets=None, cameras=(0, 1)):
    log = []
    store = Store(":memory:")
    c = FakeClient()
    svc = Service(cameras=list(cameras), reader=Reader(bad), archive=Arch(log), pipeline=Pipe(log, dets),
                  store=store, client=c, clock=clock or Clock(T), dlog=DailyLog(str(tmp_path)),
                  load_frame=lambda p: None)
    return svc, store, c, log


def test_year_before_2026_skips_at5(tmp_path):
    old = int(dt.datetime(2025, 5, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
    svc, store, c, log = make(tmp_path, Clock(old), dets=[det()])
    assert svc.run_pass() == "skipped"
    assert log == [] and store.conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0] == 0 and c.calls == 0


def test_offline_pass_queues_at3(tmp_path):
    svc, store, c, log = make(tmp_path, dets=[det()])
    c.online = False
    svc.run_pass()
    assert store.conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0] >= 1


def test_heartbeat_rules_at7(tmp_path):
    svc, store, c, log = make(tmp_path, bad=(0, 1))
    svc.run_pass()
    assert "status/miniPc/lastCycleAt" not in c.state
    svc, store, c, log = make(tmp_path, bad=(1,))
    svc.run_pass()
    assert c.state["status/miniPc/lastCycleAt"] == T


def test_skipped_camera_counters_unchanged_at7(tmp_path):
    svc, store, c, log = make(tmp_path, dets=[det()])
    svc.run_pass()
    svc.reader.bad = {1}
    before = {r["camera"]: r for r in store.candidates()}
    svc.run_pass()
    after = {r["camera"]: r for r in store.candidates()}
    assert after["1"] == before["1"] and after["0"]["hist"] != before["0"]["hist"]


def test_archive_before_inference_and_order_at9_at6(tmp_path):
    svc, store, c, log = make(tmp_path, dets=[det()])
    svc.run_pass()
    assert log[:5] == ["save"] * 5 and log[5] == "infer"
    assert svc.reader.log == [0, 1]


def test_daily_log_lines_and_no_box_in_firebase_at11(tmp_path):
    box = (987, 654, 1087, 754)
    svc, store, c, log = make(tmp_path, dets=[det(box)], cameras=(0,))
    for _ in range(6):
        svc.run_pass()
    assert "detections/tomato/T-0001/stage" in c.state
    day = "2027-01-10"
    lines = [json.loads(x) for x in open(os.path.join(str(tmp_path), "archive", day, "log.jsonl"))]
    assert len(lines) == 30
    for k in ("time", "camera", "frame", "crop", "orch_conf", "box", "probs"):
        assert k in lines[0]
    blob = json.dumps(c.state)
    assert "987" not in blob and "654" not in blob


def test_scheduler_marks_and_skips_at6():
    clock = Clock(3 * MIN)
    ran = []
    def run(mark):
        ran.append(mark)
        if len(ran) == 2: clock.now += 25 * MIN
        return "ok"
    Scheduler(clock, run).run(max_passes=4)
    assert ran[0] == 10 * MIN and ran[1] == 20 * MIN
    assert ran[2] == 50 * MIN and ran[3] == 60 * MIN      # 30 and 40 were missed, skipped
    assert all(m % (10 * MIN) == 0 for m in ran)


def test_requests_left_written_each_pass(tmp_path):
    svc, store, c, log = make(tmp_path)
    store.cap_inc("req", T)
    svc.run_pass()
    assert c.state["status/miniPc/requestsLeft"] == {"count": 29, "date": "2027-01-10"}