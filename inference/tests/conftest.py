import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from etanim_inference.store import Store
from etanim_inference.outbox import Outbox
from etanim_inference.uploader import Uploader
from etanim_inference.tracker import Tracker
from etanim_inference.grouping import Group

MIN = 60_000
HOUR = 60 * MIN
DAY = 24 * HOUR
A = (0, 0, 100, 100)


def grp(crop="tomato", box=A, stage="underripe", conf=0.9, jpeg=b"J", arch="/a/f.jpg"):
    g = Group(crop=crop, stage=stage, confidence=conf, probs={stage: conf}, box=box,
              frame_index=0, frames_seen=5, orch_conf=0.9)
    g.archive_path = arch
    g.crop_fn = lambda: jpeg
    return g


class FakeClient:
    def __init__(self):
        self.state, self.uploads, self.deleted_blobs, self.deleted = {}, {}, [], []
        self.online, self.harvested, self.requests = True, [], {}
        self.calls = 0

    def _chk(self):
        self.calls += 1
        if not self.online:
            raise ConnectionError("offline")

    def update(self, paths):
        self._chk(); self.state.update(paths)

    def upload(self, path, data):
        self._chk(); self.uploads[path] = data

    def delete(self, path):
        self._chk(); self.deleted.append(path)

    def delete_blob(self, path):
        self._chk(); self.deleted_blobs.append(path)

    def get_harvested(self):
        self._chk(); return list(self.harvested)

    def get_frame_requests(self):
        self._chk(); return dict(self.requests)


class Env:
    def __init__(self, path=":memory:"):
        self.store = Store(path)
        self.outbox = Outbox(self.store)
        self.uploader = Uploader(self.store, self.outbox)
        self.tracker = Tracker(self.store, self.outbox, self.uploader)

    def rows(self, prefix=""):
        return [r for r in self.outbox.rows() if r["key"].startswith(prefix)]


@pytest.fixture
def env():
    return Env()


@pytest.fixture
def client():
    return FakeClient()


def confirm(env, cam="cam0", box=A, stage="underripe", crop="tomato", t0=0):
    for i in range(6):
        env.tracker.process(cam, [grp(crop=crop, box=box, stage=stage)], t0 + i * 10 * MIN)
    return t0 + 5 * 10 * MIN
