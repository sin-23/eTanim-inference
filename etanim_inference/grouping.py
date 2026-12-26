from dataclasses import dataclass, field
from typing import Callable, Optional
from .config import GROUP_IOU, GROUP_MIN_FRAMES
from .geometry import iou


@dataclass
class Group:
    crop: str
    stage: str
    confidence: float
    probs: dict
    box: tuple
    frame_index: int
    frames_seen: int
    orch_conf: float
    archive_path: Optional[str] = None
    crop_fn: Optional[Callable] = None


def _drop_crop_clashes(dets, iou_thr):
    """One fruit boxed as two different crops in the same frame: keep the more confident box."""
    kept = []
    for i in sorted(range(len(dets)), key=lambda i: -dets[i].conf):
        if all(dets[k].crop == dets[i].crop or iou(dets[k].box, dets[i].box) < iou_thr for k in kept):
            kept.append(i)
    return [dets[i] for i in sorted(kept)]


def group_burst(per_frame, min_frames=GROUP_MIN_FRAMES, iou_thr=GROUP_IOU):
    """Boxes are grouped by position only. The crop is then voted over the burst (confidence-weighted,
    a tie goes to the crop seen first), so a tomato/bell pepper flicker stays one fruit."""
    groups = []  # each: {"last", "members": [(frame_index, det)]}
    for fi, dets in enumerate(per_frame):
        dets = _drop_crop_clashes(dets, iou_thr)
        pairs = sorted(((iou(g["last"], d.box), di, gi) for di, d in enumerate(dets)
                        for gi, g in enumerate(groups) if iou(g["last"], d.box) >= iou_thr),
                       key=lambda p: -p[0])
        used_d, used_g = set(), set()
        for _, di, gi in pairs:
            if di in used_d or gi in used_g:
                continue
            used_d.add(di); used_g.add(gi)
            groups[gi]["members"].append((fi, dets[di])); groups[gi]["last"] = dets[di].box
        for di, d in enumerate(dets):
            if di not in used_d:
                groups.append({"last": d.box, "members": [(fi, d)]})
    out = []
    for g in groups:
        m = g["members"]
        if len(m) < min_frames:
            continue
        seen, votes = len(m), {}
        for _, d in m:
            votes[d.crop] = votes.get(d.crop, 0.0) + d.conf
        crop = max(votes, key=votes.get)
        m = [(fi, d) for fi, d in m if d.crop == crop]  # only the winning crop's evaluator read these
        stages = {s for _, d in m for s in d.probs}
        avg = {s: sum(d.probs.get(s, 0.0) for _, d in m) / len(m) for s in sorted(stages)}
        stage = max(avg, key=avg.get)
        fi, best = max(m, key=lambda x: x[1].conf)
        out.append(Group(crop, stage, avg[stage], avg, best.box, fi, seen, best.conf))
    return out