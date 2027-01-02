import json
import numpy as np
from conftest import grp, confirm, Env, FakeClient, MIN, HOUR, DAY
from etanim_inference.outbox import send_all
from etanim_inference.requests_handler import handle_requests
from etanim_inference.uploader import encode_jpeg
from etanim_inference.bucket import cleanup


def test_offline_then_online_order_collapse_at19(env, client):
    client.online = False
    confirm(env)                                       # create + 5 updates collapse
    for i in range(3):
        env.tracker.process("cam0", [grp(stage="ripe")], 100 * MIN + i * 10 * MIN)
    assert send_all(env.store, env.outbox, client) is False
    assert len(env.rows("fruit:T-0001")) == 1          # one update per fruit
    seq_create = [r["key"] for r in env.outbox.rows()].index("create:T-0001")
    assert seq_create == 0
    client.online = True
    assert send_all(env.store, env.outbox, client) is True
    assert env.outbox.rows() == []
    st = client.state
    assert st["detections/tomato/T-0001/stage"] == "underripe"
    assert st["detections/tomato/T-0001/updatedAt"] == 120 * MIN
    assert any(k.startswith("detections/tomato/T-0001/entries/") for k in st)


def test_events_and_notifications_never_dropped_at19(env, client):
    client.online = False
    confirm(env, stage="ripe")
    for i in range(6):
        env.tracker.process("cam0", [grp(stage="damaged")], 100 * MIN + i * 10 * MIN)
    assert len(env.rows("notif:")) == 1 and len(env.rows("entry:")) == 1


def test_crash_after_send_resends_safely_at19(env, client):
    confirm(env)
    real = client.update
    def boom(p):
        real(p); raise RuntimeError("crash after write")
    client.update = boom
    try:
        send_all(env.store, env.outbox, client)
    except RuntimeError:
        pass
    client.update = real
    first = dict(client.state)
    assert env.outbox.rows() != []
    send_all(env.store, env.outbox, client)
    assert env.outbox.rows() == [] and {k: client.state[k] for k in first} == first


def test_caps_at20(env, client):
    for i in range(125):
        env.uploader.queue_auto("tomato", "T-%04d" % i, "100", b"x", 1_800_000_000_000)
    assert len(env.rows("upload:")) == 120
    assert env.uploader.queue_auto("tomato", "T-9999", "1", b"x", 1_800_000_000_000) is False
    # next garden day resets
    assert env.uploader.queue_auto("tomato", "T-9999", "1", b"x", 1_800_000_000_000 + DAY) is True


def test_jpeg_640_at20():
    img = np.random.randint(0, 255, (1000, 800, 3), np.uint8)
    data = encode_jpeg(img)
    import cv2
    out = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
    assert data[:2] == b"\xff\xd8" and max(out.shape[:2]) == 640
    small = encode_jpeg(np.zeros((50, 40, 3), np.uint8))
    assert cv2.imdecode(np.frombuffer(small, np.uint8), 1).shape[:2] == (50, 40)


def mkreq(client, fruit="T-0001", entry=None, path="evil/../x.jpg", rid="r1"):
    client.requests[rid] = {"crop": "tomato", "fruitId": fruit, "entryId": entry, "framePath": path, "requestedAt": 1}


def frame_loader(path):
    return np.full((200, 200, 3), 90, np.uint8) if path == "/a/f.jpg" else None


def entry_for_change(env):
    confirm(env)
    for i in range(6):
        env.tracker.process("cam0", [grp(stage="ripe", arch="/a/f.jpg")], 200 * MIN + i * 10 * MIN)
    return env.store.entries("T-0001")[-1]


def test_request_uses_local_path_at21(env, client):
    e = entry_for_change(env)
    mkreq(client, entry=e["entry_id"])
    handle_requests(env.store, env.outbox, client, 400 * MIN, frame_loader)
    send_all(env.store, env.outbox, client)
    assert "frames/tomato/T-0001_%s.jpg" % e["entry_id"] in client.uploads
    assert len(client.uploads) == 2 and not any("evil" in k for k in client.uploads)  # + first sighting
    assert client.deleted == ["frame_requests/r1"]


def test_unknown_entry_rejected_and_deleted_at21(env, client):
    confirm(env)
    mkreq(client, entry="999")
    handle_requests(env.store, env.outbox, client, 400 * MIN, frame_loader)
    send_all(env.store, env.outbox, client)
    assert len(client.uploads) == 1 and client.deleted == ["frame_requests/r1"]


def test_missing_archive_rejected_at21(env, client):
    e = entry_for_change(env)
    mkreq(client, entry=e["entry_id"])
    handle_requests(env.store, env.outbox, client, 400 * MIN, lambda p: None)
    send_all(env.store, env.outbox, client)
    assert len(client.uploads) == 1 and client.deleted == ["frame_requests/r1"]


def test_request_cap_30_at21(env, client):
    e = entry_for_change(env)
    for i in range(32):
        mkreq(client, entry=e["entry_id"], rid="r%d" % i)
        env.store.conn.execute("DELETE FROM images"); env.store.conn.execute("DELETE FROM outbox")
        handle_requests(env.store, env.outbox, client, 400 * MIN, frame_loader)
        send_all(env.store, env.outbox, client)
        client.requests.pop("r%d" % i, None)
    assert len(client.uploads) == 1  # same path overwritten
    n = env.store.cap_count("req", 400 * MIN)
    assert n == 30


def test_failed_upload_leaves_request_at21(env, client):
    e = entry_for_change(env)
    mkreq(client, entry=e["entry_id"])
    handle_requests(env.store, env.outbox, client, 400 * MIN, frame_loader)
    client.online = False
    send_all(env.store, env.outbox, client)
    assert client.deleted == []
    client.online = True
    handle_requests(env.store, env.outbox, client, 410 * MIN, frame_loader)   # again next pass: no double count
    assert env.store.cap_count("req", 400 * MIN) == 1
    send_all(env.store, env.outbox, client)
    assert client.deleted == ["frame_requests/r1"] and len(client.uploads) == 2


def test_bucket_cleanup_at22(env, client):
    for i in range(36):
        env.store.add_image("frames/tomato/x%02d.jpg" % i, 100_000_000, 1000 + i)
    cleanup(env.store, env.outbox, 1_800_000_000_000)
    send_all(env.store, env.outbox, client)
    assert client.deleted_blobs == ["frames/tomato/x%02d.jpg" % i for i in range(24)]
    assert env.store.bucket_bytes() == 1_200_000_000
    assert not hasattr(client, "list_blobs")


def test_bucket_below_90_does_nothing(env, client):
    env.store.add_image("a", 3_000_000_000, 1)
    cleanup(env.store, env.outbox, 1_800_000_000_000)
    assert env.outbox.rows() == []


def test_restart_at23(tmp_path):
    p = str(tmp_path / "s.db")
    e1 = Env(p)
    confirm(e1)
    e1.store.conn.close()
    e2 = Env(p)
    assert e2.store.fruit("T-0001") is not None and len(e2.outbox.rows()) > 0
    confirm(e2, box=(500, 500, 600, 600), t0=3 * HOUR)
    assert {f["id"] for f in e2.store.fruits()} == {"T-0001", "T-0002"}


def test_failed_upload_does_not_block_database_writes(env, client):
    def broken(path, data):
        raise ConnectionError("storage down")
    client.upload = broken
    env.outbox.enqueue("upload:a", "upload", {"path": "a", "ts": 1}, blob=b"x")
    env.outbox.enqueue("reqdel:r1", "delete", {"path": "frame_requests/r1"})
    env.outbox.enqueue("heartbeat", "update", {"paths": {"status/miniPc/lastCycleAt": 5}})
    assert send_all(env.store, env.outbox, client) is False
    assert client.state == {"status/miniPc/lastCycleAt": 5} and client.deleted == []
    assert [r["key"] for r in env.outbox.rows()] == ["upload:a", "reqdel:r1"]
    del client.upload
    assert send_all(env.store, env.outbox, client) is True
    assert client.deleted == ["frame_requests/r1"] and env.outbox.rows() == []