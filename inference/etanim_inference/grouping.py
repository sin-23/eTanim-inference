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


def group_burst(per_frame, min_frames=GROUP_MIN_FRAMES, iou_thr=GROUP_IOU):
    groups = []  # each: {"crop", "last", "members": [(frame_index, det)]}
    for fi, dets in enumerate(per_frame):
        pairs = sorted(((iou(g["last"], d.box), di, gi) for di, d in enumerate(dets)
                        for gi, g in enumerate(groups) if g["crop"] == d.crop and iou(g["last"], d.box) >= iou_thr),
                       key=lambda p: -p[0])
        used_d, used_g = set(), set()
        for _, di, gi in pairs:
            if di in used_d or gi in used_g:
                continue
            used_d.add(di); used_g.add(gi)
            groups[gi]["members"].append((fi, dets[di])); groups[gi]["last"] = dets[di].box
        for di, d in enumerate(dets):
            if di not in used_d:
                groups.append({"crop": d.crop, "last": d.box, "members": [(fi, d)]})
    out = []
    for g in groups:
        m = g["members"]
        if len(m) < min_frames:
            continue
        stages = {s for _, d in m for s in d.probs}
        avg = {s: sum(d.probs.get(s, 0.0) for _, d in m) / len(m) for s in sorted(stages)}
        stage = max(avg, key=avg.get)
        fi, best = max(m, key=lambda x: x[1].conf)
        out.append(Group(g["crop"], stage, avg[stage], avg, best.box, fi, len(m), best.conf))
    return out
