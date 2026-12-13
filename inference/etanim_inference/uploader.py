import cv2
import numpy as np
from .config import CAP_AUTO, IMG_MAX


def frame_path(crop, fruit_id, entry_id):
    return "frames/%s/%s_%s.jpg" % (crop, fruit_id, entry_id)


def encode_jpeg(img):
    h, w = img.shape[:2]
    s = IMG_MAX / max(h, w)
    if s < 1:
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()


def crop_jpeg(frame, box):
    x1, y1, x2, y2 = (int(v) for v in box)
    h, w = frame.shape[:2]
    img = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    return encode_jpeg(img) if img.size else None


class Uploader:
    def __init__(self, store, outbox):
        self.store, self.outbox = store, outbox

    def queue(self, kind, crop, fruit_id, entry_id, jpeg, now_ms, limit):
        """Queue one image upload if today's cap for `kind` allows it. jpeg may be bytes or a callable."""
        if self.store.cap_count(kind, now_ms) >= limit:
            return False
        path = frame_path(crop, fruit_id, entry_id)
        data = jpeg() if callable(jpeg) else jpeg
        if not data:
            return False
        if self.outbox.enqueue("upload:" + path, "upload", {"path": path, "ts": now_ms}, blob=data):
            self.store.cap_inc(kind, now_ms)
        return True

    def queue_auto(self, crop, fruit_id, entry_id, jpeg, now_ms):
        return self.queue("auto", crop, fruit_id, entry_id, jpeg, now_ms, CAP_AUTO)
