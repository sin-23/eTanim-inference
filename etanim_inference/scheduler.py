import logging
from .config import PASS_MS
from .timeutil import next_mark

log = logging.getLogger(__name__)


class Scheduler:
    """Clock-aligned 10-minute passes, one at a time; marks missed by a slow pass are skipped and logged."""

    def __init__(self, clock, run_pass):
        self.clock, self.run_pass = clock, run_pass

    def run(self, max_passes=None):
        floor, n = 0, 0
        while max_passes is None or n < max_passes:
            mark = max(next_mark(self.clock.now_ms()), floor)
            self.clock.sleep_until(mark)
            self.run_pass(mark)
            n += 1
            floor = mark + PASS_MS
            skipped = (next_mark(self.clock.now_ms()) - floor) // PASS_MS
            if skipped > 0:
                log.warning("pass overran: skipped %d mark(s)", skipped)
