import datetime as dt
from .config import GARDEN_OFFSET_MS, PASS_MS


def garden_date(ms):
    return dt.datetime.fromtimestamp((ms + GARDEN_OFFSET_MS) / 1000, dt.timezone.utc).strftime("%Y-%m-%d")


def year_of(ms):
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).year


def next_mark(ms):
    """First 10-minute mark at or after ms."""
    return -(-ms // PASS_MS) * PASS_MS


class Clock:
    def now_ms(self):
        import time
        return int(time.time() * 1000)

    def sleep_until(self, ms):
        import time
        while True:
            left = (ms - self.now_ms()) / 1000
            if left <= 0:
                return
            time.sleep(min(left, 30))
