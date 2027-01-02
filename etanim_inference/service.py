import logging
from .config import MIN_YEAR, GARDEN_OFFSET_MS, CAP_REQ
from .grouping import group_burst
from .outbox import Outbox, send_all
from .tracker import Tracker
from .uploader import Uploader, crop_jpeg
from .harvest import check_harvest
from .requests_handler import handle_requests
from .bucket import cleanup
from .timeutil import year_of, garden_date

log = logging.getLogger(__name__)


class Service:
    def __init__(self, cameras, reader, archive, pipeline, store, client, clock, dlog, load_frame):
        self.cameras, self.reader, self.archive, self.pipeline = cameras, reader, archive, pipeline
        self.store, self.client, self.clock, self.dlog, self.load_frame = store, client, clock, dlog, load_frame
        self.outbox = Outbox(store)
        self.tracker = Tracker(store, self.outbox, Uploader(store, self.outbox))

    def run_pass(self, mark=None):
        start = self.clock.now_ms()
        log.info("pass starting")
        if year_of(start) < MIN_YEAR:
            log.warning("clock year %d: pass skipped", year_of(start))
            return "skipped"
        send_all(self.store, self.outbox, self.client)
        done = 0
        for cam in self.cameras:
            try:
                if self._camera(cam):
                    done += 1
            except Exception:
                log.exception("camera %s failed: skipped this pass", cam)
        if done:
            self.outbox.enqueue("heartbeat", "update", {"paths": {"status/miniPc/lastCycleAt": start}}, collapse=True)
        now = self.clock.now_ms()
        check_harvest(self.store, self.outbox, self.client, now)
        self._requests(now)
        cleanup(self.store, self.outbox, now)
        send_all(self.store, self.outbox, self.client)
        log.info("pass done: %d camera(s) processed", done)
        return "ok"

    def _requests(self, now):
        found = handle_requests(self.store, self.outbox, self.client, now, self.load_frame)
        left = max(0, CAP_REQ - self.store.cap_count("req", now))
        self.outbox.enqueue("quota", "update", {"paths": {"status/miniPc/requestsLeft":
                            {"count": left, "date": garden_date(now)}}}, collapse=True)
        return found

    def check_requests(self):
        """Between passes: answer snapshot requests without waiting for the next one."""
        now = self.clock.now_ms()
        if year_of(now) >= MIN_YEAR and self._requests(now):
            send_all(self.store, self.outbox, self.client)

    def _camera(self, cam):
        frames = self.reader.read_burst(cam)
        if frames is None:
            return False
        now = self.clock.now_ms()
        paths = [self.archive.save(cam, f, now, i) for i, f in enumerate(frames)]  # archive before inference
        per_frame = []
        for i, f in enumerate(frames):
            dets = self.pipeline.process_frame(f)
            for d in dets:
                self.dlog.append(now, {"time": now, "camera": cam, "frame": i, "crop": d.crop, "orch_conf": d.conf,
                                       "box": list(d.box), "probs": d.probs})
            per_frame.append(dets)
        groups = group_burst(per_frame)
        for g in groups:
            g.archive_path = paths[g.frame_index]
            g.crop_fn = (lambda g=g: crop_jpeg(frames[g.frame_index], g.box))
        self.tracker.process(str(cam), groups, now)
        return True