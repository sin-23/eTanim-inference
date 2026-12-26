import logging
import numpy as np
from etanim_inference.camera import CameraReader
from etanim_inference.archive import Archive

GOOD = np.full((10, 10, 3), 120, np.uint8)
BLACK = np.zeros((10, 10, 3), np.uint8)


class Cap:
    def __init__(self, frames, opened=True): self.frames, self.opened, self.i = frames, opened, 0
    def isOpened(self): return self.opened
    def read(self):
        f = self.frames[self.i % len(self.frames)]; self.i += 1
        return (f is not None), f
    def release(self): pass


def reader(opens, frames):
    calls = []
    def open_fn(idx):
        calls.append(idx); return opens.pop(0)
    return CameraReader(open_fn, sleep=lambda s: None), calls


def test_good_burst():
    r, _ = reader([Cap([GOOD])], None)
    assert len(r.read_burst(0)) == 5


def test_open_retried_once_then_skipped_at7():
    r, calls = reader([Cap([GOOD], False), Cap([GOOD], False)], None)
    assert r.read_burst(0) is None and calls == [0, 0]
    r, calls = reader([Cap([GOOD], False), Cap([GOOD])], None)
    assert r.read_burst(0) is not None and calls == [0, 0]


def test_needs_three_valid_frames_at7():
    r, _ = reader([Cap([GOOD, BLACK, None, BLACK, GOOD])], None)
    assert r.read_burst(0) is None
    r, _ = reader([Cap([GOOD, BLACK, GOOD, None, GOOD])], None)
    assert len(r.read_burst(0)) == 3


def test_archive_guard_at9(tmp_path, caplog):
    free = {"v": 50e9}
    saved = []
    a = Archive(str(tmp_path), free_fn=lambda: free["v"], writer=lambda p, f: saved.append(p) or True)
    assert a.save("0", GOOD, 1_800_000_000_000, 0)
    free["v"] = 10e9
    with caplog.at_level(logging.WARNING):
        assert a.save("0", GOOD, 1_800_000_000_001, 1)
    assert "free" in caplog.text
    free["v"] = 4e9
    assert a.save("0", GOOD, 1_800_000_000_002, 2) is None
    assert len(saved) == 2
