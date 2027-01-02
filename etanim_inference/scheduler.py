import logging
from .config import PASS_MS
from .timeutil import next_mark

log = logging.getLogger(__name__)
IDLE_MS = 30_000


class Scheduler:
    """Clock-aligned 10-minute passes, one at a time; marks missed by a slow pass are skipped and logged."""

    def __init__(self, clock, run_pass, idle=None):
        self.clock, self.run_pass, self.idle = clock, run_pass, idle

    def _wait(self, mark):
        """Sleep until the mark, running `idle` every 30 s on the way."""
        while self.idle and mark - self.clock.now_ms() > IDLE_MS:
            self.clock.sleep_until(self.clock.now_ms() + IDLE_MS)
            try:
                self.idle()
            except Exception:
                log.exception("between-pass check failed")
        self.clock.sleep_until(mark)

    def run(self, max_passes=None):
        floor, n = 0, 0
        while max_passes is None or n < max_passes:
            mark = max(next_mark(self.clock.now_ms()), floor)
            self._wait(mark)
            self.run_pass(mark)
            n += 1
            floor = mark + PASS_MS
            skipped = (next_mark(self.clock.now_ms()) - floor) // PASS_MS
            if skipped > 0:
                log.warning("pass overran: skipped %d mark(s)", skipped)