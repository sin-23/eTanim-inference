import logging, os, shutil
from .config import DISK_WARN, DISK_STOP
from .timeutil import garden_date

log = logging.getLogger(__name__)


def _write(path, frame):
    import cv2
    return cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 90])


class Archive:
    """Every captured full frame, never deleted automatically. Disk guard: warn, then stop archiving only."""

    def __init__(self, root, free_fn=None, writer=_write):
        self.root = os.path.join(root, "archive")
        os.makedirs(self.root, exist_ok=True)
        self.free_fn = free_fn or (lambda: shutil.disk_usage(self.root).free)
        self.writer = writer

    def save(self, camera, frame, ms, idx):
        free = self.free_fn()
        if free < DISK_STOP:
            log.error("disk free %.1f GB: archiving stopped", free / 1e9)
            return None
        if free < DISK_WARN:
            log.warning("disk free %.1f GB is low", free / 1e9)
        d = os.path.join(self.root, garden_date(ms), str(camera))
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "%d_%d.jpg" % (ms, idx))
        return path if self.writer(path, frame) else None
