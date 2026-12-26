import json
from conftest import grp, confirm, A, MIN, HOUR, DAY, Env

AA = (0, 0, 100, 100)


def fruit(env, i="T-0001"):
    return env.store.fruit(i)


def test_match_rules_at12(env):
    confirm(env)
    t = 100 * MIN
    env.tracker.process("cam0", [grp(box=(56, 0, 156, 100))], t)       # IoU 0.28: no match
    assert fruit(env)["last_seen"] != t and len(env.store.candidates()) == 1
    env.tracker.process("cam0", [grp(crop="eggplant")], t + 1)           # other crop
    env.tracker.process("cam1", [grp()], t + 2)                          # other camera
    assert len(env.store.candidates()) == 3 and fruit(env)["last_seen"] != t


def test_one_to_one_highest_iou_first_at12(env):
    confirm(env)
    t = 100 * MIN
    env.tracker.process("cam0", [grp(box=(53, 0, 153, 100)), grp(box=(30, 0, 130, 100))], t)
    assert fruit(env)["box"] == (30, 0, 130, 100)
    assert len(env.store.candidates()) == 1


def test_confirm_six_of_eight_at13(env):
    for i, seen in enumerate([1, 1, 0, 1, 1, 1, 1]):
        env.tracker.process("cam0", [grp()] if seen else [], i * 10 * MIN)
        if i < 6:
            assert fruit(env) is None
    f = fruit(env)
    assert f["id"] == "T-0001" and f["first_seen"] == 0
    assert len(env.rows("create:")) == 1 and len(env.rows("upload:")) == 1


def test_five_not_enough_and_drop_after_three_unseen_at13(env):
    for i in range(5):
        env.tracker.process("cam0", [grp()], i * 10 * MIN)
    assert fruit(env) is None and len(env.store.candidates()) == 1
    env.tracker.process("cam0", [], 60 * MIN)
    env.tracker.process("cam0", [], 70 * MIN)
    assert len(env.store.candidates()) == 1
    env.tracker.process("cam0", [], 80 * MIN)
    assert env.store.candidates() == []


def test_skipped_passes_do_not_count_at13(env):
    env.tracker.process("cam0", [grp()], 0)
    # three passes skipped for cam0: tracker is not called at all
    assert len(env.store.candidates()) == 1


def test_ids_per_crop_never_reused(env):
    confirm(env)
    confirm(env, box=(500, 500, 600, 600), crop="eggplant")
    confirm(env, box=(300, 300, 400, 400), t0=2 * HOUR)
    ids = {f["id"] for f in env.store.fruits()}
    assert ids == {"T-0001", "T-0002", "E-0001"}


def test_stage_change_needs_hold_at14(env):
    confirm(env)
    base = 200 * MIN
    for i in range(5):
        env.tracker.process("cam0", [grp(stage="ripe")], base + i * 10 * MIN)
    assert fruit(env)["stage"] == "underripe" and not env.rows("notif:")
    env.tracker.process("cam0", [grp(stage="ripe")], base + 50 * MIN)
    assert fruit(env)["stage"] == "ripe"
    n = env.rows("notif:harvest_ready")
    assert len(n) == 1
    assert len(env.rows("upload:")) == 1  # only the first sighting, none for the change
    assert len(env.store.entries("T-0001")) == 2


def test_flicker_changes_nothing_at14(env):
    confirm(env)
    for i in range(12):
        env.tracker.process("cam0", [grp(stage="ripe" if i % 2 else "underripe")], 200 * MIN + i * 10 * MIN)
    assert fruit(env)["stage"] == "underripe" and len(env.store.entries("T-0001")) == 1


def test_damaged_sends_no_harvest_ready_at14(env):
    confirm(env)
    for i in range(6):
        env.tracker.process("cam0", [grp(stage="damaged")], 200 * MIN + i * 10 * MIN)
    assert fruit(env)["stage"] == "damaged" and not env.rows("notif:")


def test_updates_only_three_fields_and_no_harvest_fields_at15(env):
    confirm(env)
    env.store.set_harvested([("T-0001", 5)])
    env.tracker.process("cam0", [grp(stage="ripe")], 300 * MIN)
    row = env.rows("fruit:T-0001")[0]
    keys = sorted(k.split("/")[-1] for k in row["payload"]["paths"])
    assert keys == ["confidence", "stage", "updatedAt"]
    for r in env.outbox.rows():
        assert "harvested" not in json.dumps(r["payload"])
    assert fruit(env)["last_seen"] == 300 * MIN  # still tracked


def test_ripe_reminder_at16(env):
    confirm(env, stage="ripe")          # first ripe event at t=50min
    t0 = 50 * MIN
    assert len(env.rows("notif:harvest_ready")) == 1
    env.tracker.process("cam0", [grp(stage="ripe")], t0 + DAY - MIN)
    assert len(env.rows("notif:harvest_ready")) == 1
    env.tracker.process("cam0", [grp(stage="ripe")], t0 + DAY)
    assert len(env.rows("notif:harvest_ready")) == 2 and len(env.rows("upload:")) == 2
    env.tracker.process("cam0", [grp(stage="ripe")], t0 + DAY + 10 * MIN)
    assert len(env.rows("notif:harvest_ready")) == 2


def test_no_reminder_when_harvested_or_unseen_at16(env):
    confirm(env, stage="ripe")
    t0 = 50 * MIN
    env.tracker.process("cam0", [], t0 + DAY)
    assert len(env.rows("notif:harvest_ready")) == 1
    env.store.set_harvested([("T-0001", 1)])
    env.tracker.process("cam0", [grp(stage="ripe")], t0 + DAY + MIN)
    assert len(env.rows("notif:harvest_ready")) == 1


def test_expiry_after_seven_days_at17(env):
    confirm(env)
    env.tracker.process("cam0", [], 50 * MIN + 7 * DAY)
    assert fruit(env)["closed"] == 1
    env.tracker.process("cam0", [grp()], 50 * MIN + 7 * DAY + 10 * MIN)
    assert fruit(env) is not None and len(env.store.candidates()) == 1
