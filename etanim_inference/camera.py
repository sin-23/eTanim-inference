import logging, time
from .config import BURST, MIN_VALID, BURST_GAP_S

log = logging.getLogger(__name__)


def _valid(ok, f):
    return bool(ok) and f is not None and getattr(f, "size", 0) > 0 and float(f.mean()) >= 2.0


class CameraReader:
    def __init__(self, open_fn, sleep=time.sleep):
        self.open_fn, self.sleep = open_fn, sleep

    def _open(self, idx):
        for _ in range(2):  # retried once
            try:
                cap = self.open_fn(idx)
                if cap.isOpened():
                    return cap
                cap.release()
            except Exception as e:
                log.warning("camera %s open error: %s", idx, e)
        return None

    def read_burst(self, idx):
        cap = self._open(idx)
        if cap is None:
            log.warning("camera %s will not open: skipped this pass", idx)
            return None
        frames = []
        try:
            for i in range(BURST):
                if i:
                    self.sleep(BURST_GAP_S)
                ok, f = cap.read()
                if _valid(ok, f):
                    frames.append(f)
        finally:
            cap.release()
        if len(frames) < MIN_VALID:
            log.warning("camera %s gave %d valid frames: skipped this pass", idx, len(frames))
            return None
        return frames
