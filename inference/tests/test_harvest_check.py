from conftest import grp, confirm, MIN, HOUR
from etanim_inference.harvest import check_harvest


def seen(env, t=200 * MIN):
    env.tracker.process("cam0", [grp()], t)


def test_harvest_check_at18(env, client):
    confirm(env); seen(env)                        # last seen at 200 min
    client.harvested = [{"crop": "tomato", "fruitId": "T-0001", "harvestedAt": 10 * MIN}]
    check_harvest(env.store, env.outbox, client, 210 * MIN)
    assert len(env.rows("notif:harvest_check_T-0001_")) == 1
    check_harvest(env.store, env.outbox, client, 70 * MIN)                      # same harvestedAt
    assert len(env.rows("notif:harvest_check_")) == 1
    client.harvested = [{"crop": "tomato", "fruitId": "T-0001", "harvestedAt": 20 * MIN}]
    check_harvest(env.store, env.outbox, client, 80 * MIN)                      # new harvestedAt
    assert len(env.rows("notif:harvest_check_")) == 2
    p = env.rows("notif:harvest_check_T-0001_%d" % (20 * MIN))[0]["payload"]["paths"]
    v = list(p.values())[0]
    assert v["type"] == "harvest_check" and v["harvestedAt"] == 20 * MIN and v["crop"] == "tomato"


def test_not_seen_one_hour_after_gives_none_at18(env, client):
    confirm(env)                                   # last seen 50 min
    client.harvested = [{"crop": "tomato", "fruitId": "T-0001", "harvestedAt": 10 * MIN + HOUR - 1}]
    check_harvest(env.store, env.outbox, client, 90 * MIN)
    assert env.rows("notif:harvest_check_") == []


def test_undo_clears_cache_no_second_check_at18(env, client):
    confirm(env); seen(env)
    client.harvested = [{"crop": "tomato", "fruitId": "T-0001", "harvestedAt": 10 * MIN}]
    check_harvest(env.store, env.outbox, client, 60 * MIN)
    client.harvested = []                                                        # user undid it
    check_harvest(env.store, env.outbox, client, 70 * MIN)
    assert env.store.harvested_ids() == set()
    client.harvested = [{"crop": "tomato", "fruitId": "T-0001", "harvestedAt": 10 * MIN}]  # same value restored
    check_harvest(env.store, env.outbox, client, 80 * MIN)
    assert len(env.rows("notif:harvest_check_")) == 1


def test_failed_read_keeps_cache(env, client):
    confirm(env)
    env.store.set_harvested([("T-0001", 1)])
    client.online = False
    check_harvest(env.store, env.outbox, client, 60 * MIN)
    assert env.store.harvested_ids() == {"T-0001"}
