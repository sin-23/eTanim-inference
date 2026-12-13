from .config import BUCKET_LIMIT, BUCKET_HIGH, BUCKET_LOW
from .timeutil import garden_date


def cleanup(store, outbox, now_ms, force=False):
    """Once a day: at 90% of the limit queue deletes of the oldest images until 30% (never lists the bucket)."""
    day = garden_date(now_ms)
    if not force and store.meta("bucket_checked") == day:
        return
    with store.tx():
        store.set_meta("bucket_checked", day)
        total = store.bucket_bytes()
        if total < BUCKET_HIGH * BUCKET_LIMIT:
            return
        for img in store.oldest_images():
            if total <= BUCKET_LOW * BUCKET_LIMIT:
                break
            outbox.enqueue("delblob:" + img["path"], "delete_blob", {"path": img["path"]})
            store.mark_deleting(img["path"])
            total -= img["size"]
