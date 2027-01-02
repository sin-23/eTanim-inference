import logging
from .config import CHECK_DELAY_MS

log = logging.getLogger(__name__)


def check_harvest(store, outbox, client, now_ms):
    """Refresh the harvested cache; write one harvest_check per (fruit, harvestedAt) (FR-23)."""
    try:
        items = client.get_harvested()
    except Exception as e:
        log.warning("harvested read failed: %s", e)
        return False
    with store.tx():
        store.set_harvested([(i["fruitId"], i["harvestedAt"]) for i in items])
        for it in items:
            fid, at = it["fruitId"], it["harvestedAt"]
            f = store.fruit(fid)
            if not f or store.has_check(fid, at) or f["last_seen"] < at + CHECK_DELAY_MS:
                continue
            if f["stage"] == "ripe" and f["pending_stage"] == "underripe":
                continue  # may be a new fruit in this spot (tracker.py): wait for the hold
            name = "harvest_check_%s_%s" % (fid, at)
            msg = "%s %s was marked harvested but is still being detected" % (f["crop"].replace("_", " ").capitalize(), fid)
            outbox.enqueue("notif:" + name, "update", {"paths": {"notifications/" + name: {
                "type": "harvest_check", "source": "miniPc", "message": msg, "createdAt": now_ms,
                "crop": f["crop"], "fruitId": fid, "harvestedAt": at}}})
            store.add_check(fid, at)
    return True