from conftest import grp, confirm, MIN, HOUR
from etanim_inference.harvest import check_harvest
from etanim_inference.scheduler import Scheduler
from etanim_inference.config import HOLD_N, PASS_MS


def run(env, stage, t0):
    for i in range(HOLD_N):
        env.tracker.process("cam0", [grp(stage=stage)], t0 + i * 10 * MIN)


def test_harvested_ripe_then_underripe_is_a_new_fruit(env, client):
    confirm(env, stage="ripe")
    env.store.set_harvested([("T-0001", 60 * MIN)])
    client.harvested = [{"crop": "tomato", "fruitId": "T-0001", "harvestedAt": 60 * MIN}]
    env.tracker.process("cam0", [grp(stage="underripe")], 130 * MIN)
    check_harvest(env.store, env.outbox, client, 130 * MIN)
    assert env.rows("notif:harvest_check_") == []          # waits while undecided
    run(env, "underripe", 140 * MIN)
    assert env.store.fruit("T-0001")["closed"] == 1
    assert env.store.fruit("T-0002")["stage"] == "underripe"


def test_not_harvested_keeps_its_id(env):
    confirm(env, stage="ripe")
    run(env, "underripe", 100 * MIN)
    assert env.store.fruit("T-0002") is None and env.store.fruit("T-0001")["stage"] == "underripe"


def test_idle_runs_between_passes():
    class C:
        t = 1
        def now_ms(self): return self.t
        def sleep_until(self, ms): self.t = max(self.t, ms)
    c, calls, passes = C(), [], []
    Scheduler(c, passes.append, lambda: calls.append(c.t)).run(max_passes=1)
    assert passes == [PASS_MS] and len(calls) == (PASS_MS - 2) // 30_000