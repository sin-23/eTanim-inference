from .config import (MATCH_IOU, HOLD_N, HOLD_WINDOW, CAND_DROP, EXPIRY_MS, REMINDER_MS)
from .geometry import iou
from .uploader import frame_path


def _match(groups, items):
    """One box per item, highest IoU first. Returns {group_index: item}."""
    pairs = sorted(((iou(it["box"], g.box), gi, ii) for gi, g in enumerate(groups) for ii, it in enumerate(items)
                    if it["crop"] == g.crop and iou(it["box"], g.box) >= MATCH_IOU), key=lambda p: -p[0])
    out, ug, ui = {}, set(), set()
    for _, gi, ii in pairs:
        if gi in ug or ii in ui:
            continue
        ug.add(gi); ui.add(ii); out[gi] = items[ii]
    return out


def _push(hist, v):
    return (list(hist) + [v])[-HOLD_WINDOW:]


class Tracker:
    def __init__(self, store, outbox, uploader):
        self.store, self.outbox, self.uploader = store, outbox, uploader

    def process(self, camera, groups, now_ms):
        with self.store.tx():
            self._process(camera, groups, now_ms)

    def _process(self, camera, groups, now):
        s = self.store
        fruits = [f for f in s.fruits(camera) if not f["closed"]]
        matched = _match(groups, fruits)
        seen_ids = set()
        for gi, f in matched.items():
            seen_ids.add(f["id"]); self._seen(f, groups[gi], now)
        for f in fruits:
            if f["id"] not in seen_ids:
                self._unseen(f, now)
        rest = [i for i in range(len(groups)) if i not in matched]
        cands = s.candidates(camera)
        cm = _match([groups[i] for i in rest], cands)
        hit = set()
        for k, c in cm.items():
            hit.add(c["id"]); self._cand_seen(c, groups[rest[k]], now)
        for c in cands:
            if c["id"] not in hit:
                self._cand_unseen(c)
        for k, i in enumerate(rest):
            if k not in cm:
                s.add_candidate(camera, groups[i].crop, groups[i], now)

    # candidates
    def _cand_seen(self, c, g, now):
        hist = _push(c["hist"], 1)
        if sum(hist) >= HOLD_N:
            self.store.delete_candidate(c["id"])
            self._create(c, g, now)
        else:
            self.store.update_candidate(c["id"], hist=hist, unseen=0, stage=g.stage, confidence=g.confidence,
                                        box=g.box, last_ms=now)

    def _cand_unseen(self, c):
        if c["unseen"] + 1 >= CAND_DROP:
            self.store.delete_candidate(c["id"])
        else:
            self.store.update_candidate(c["id"], hist=_push(c["hist"], 0), unseen=c["unseen"] + 1)

    def _create(self, c, g, now):
        s = self.store
        fid = s.next_id(c["crop"])
        s.add_fruit(fid, c["crop"], c["camera"], g.stage, g.confidence, g.box, c["first_ms"], now)
        eid, paths = self._event(fid, c["crop"], g.stage, g.probs.get(g.stage, 0.0), now, g)
        paths[self._base(c["crop"], fid) + "/firstSeen"] = c["first_ms"]
        self.outbox.enqueue("create:" + fid, "update", {"paths": paths})
        self.uploader.queue_auto(c["crop"], fid, eid, g.crop_fn, now)
        if g.stage == "ripe":
            s.update_fruit(fid, ripe_first_ms=now)
            self._notify_ripe(fid, c["crop"], eid, now)

    # confirmed fruit
    @staticmethod
    def _base(crop, fid):
        return "detections/%s/%s" % (crop, fid)

    def _event(self, fid, crop, stage, conf, now, g):
        s = self.store
        eid = str(now)
        while s.find_entry(fid, eid):
            eid = str(int(eid) + 1)
        fp = frame_path(crop, fid, eid)
        s.add_entry(fid, eid, crop, stage, conf, now, fp, g.archive_path, g.box)
        b = self._base(crop, fid)
        return eid, {b + "/entries/" + eid: {"stage": stage, "confidence": conf, "timestamp": now, "framePath": fp},
                     b + "/stage": stage, b + "/confidence": conf, b + "/updatedAt": now}

    def _notify_ripe(self, fid, crop, eid, now):
        if fid in self.store.harvested_ids():
            return
        name = "harvest_ready_%s_%s" % (fid, eid)
        msg = "%s %s is ripe" % (crop.replace("_", " ").capitalize(), fid)
        self.outbox.enqueue("notif:" + name, "update", {"paths": {"notifications/" + name: {
            "type": "harvest_ready", "source": "miniPc", "message": msg, "createdAt": now, "crop": crop,
            "fruitId": fid}}})

    def _seen(self, f, g, now):
        s, fid, crop = self.store, f["id"], f["crop"]
        stage, ps, ph = f["stage"], f["pending_stage"], f["pending_hist"]
        if g.stage != stage:
            ps, ph = (g.stage, [1]) if ps != g.stage else (ps, _push(ph, 1))
        elif ps:
            ph = _push(ph, 0)
            if sum(ph) == 0:
                ps, ph = None, []
        # A picked fruit cannot turn underripe again: this is a new fruit in the old spot.
        if stage == "ripe" and ps == "underripe" and sum(ph) >= HOLD_N and fid in s.harvested_ids():
            s.update_fruit(fid, closed=1)
            self._create({"crop": crop, "camera": f["camera"], "first_ms": now}, g, now)
            return
        upd = {"last_seen": now, "box": g.box}
        ripe_first = f["ripe_first_ms"]
        if ps and sum(ph) >= HOLD_N:
            stage, ps, ph = ps, None, []
            eid, paths = self._event(fid, crop, stage, g.probs.get(stage, 0.0), now, g)
            self.outbox.enqueue("entry:%s:%s" % (fid, eid), "update", {"paths": paths})
            if stage == "ripe":
                ripe_first = ripe_first or now
                self._notify_ripe(fid, crop, eid, now)
        elif (stage == "ripe" and ripe_first and not f["reminder_sent"] and now - ripe_first >= REMINDER_MS
              and fid not in s.harvested_ids()):
            eid, paths = self._event(fid, crop, stage, g.probs.get(stage, 0.0), now, g)
            self.outbox.enqueue("entry:%s:%s" % (fid, eid), "update", {"paths": paths})
            self._notify_ripe(fid, crop, eid, now)
            self.uploader.queue_auto(crop, fid, eid, g.crop_fn, now)
            upd["reminder_sent"] = 1
        conf = g.probs.get(stage, 0.0)
        s.update_fruit(fid, stage=stage, confidence=conf, pending_stage=ps, pending_hist=ph,
                       ripe_first_ms=ripe_first, **upd)
        b = self._base(crop, fid)
        self.outbox.enqueue("fruit:" + fid, "update", {"paths": {b + "/updatedAt": now, b + "/stage": stage,
                                                                  b + "/confidence": conf}}, collapse=True)

    def _unseen(self, f, now):
        upd = {}
        if f["pending_stage"]:
            ph = _push(f["pending_hist"], 0)
            upd.update(pending_hist=ph, pending_stage=f["pending_stage"] if sum(ph) else None)
        if now - f["last_seen"] >= EXPIRY_MS:
            upd["closed"] = 1
        if upd:
            self.store.update_fruit(f["id"], **upd)