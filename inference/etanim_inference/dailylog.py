import json, os
from .timeutil import garden_date


class DailyLog:
    """archive/{garden date}/log.jsonl, one line per box. Boxes stay on the Mini PC."""

    def __init__(self, root):
        self.root = os.path.join(root, "archive")

    def append(self, ms, record):
        d = os.path.join(self.root, garden_date(ms))
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
