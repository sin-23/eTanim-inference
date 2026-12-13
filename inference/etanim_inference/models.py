from dataclasses import dataclass
from .config import CUTOFF, CROPS, STAGES

ORCH_TO_CROP = {"bellpepper": "bell_pepper", "tomato": "tomato", "eggplant": "eggplant"}


class StartupError(Exception):
    pass


@dataclass
class Det:
    crop: str
    conf: float
    box: tuple
    probs: dict


def build_crop_map(orch_names, eval_classes):
    """orchestrator class name -> crop key; refuses to start on any mismatch (FR-2)."""
    cmap = {}
    for n in orch_names:
        crop = ORCH_TO_CROP.get(str(n).lower())
        if crop is None:
            raise StartupError("orchestrator class '%s' has no crop mapping" % n)
        cmap[n] = crop
    for crop in set(cmap.values()) | set(CROPS):
        if crop not in eval_classes:
            raise StartupError("no evaluator for crop '%s'" % crop)
        if sorted(eval_classes[crop]) != sorted(STAGES):
            raise StartupError("evaluator '%s' classes %s are not %s" % (crop, sorted(eval_classes[crop]), list(STAGES)))
    return cmap


class Pipeline:
    """Orchestrator, 0.70 cutoff, hard-routing of each crop to its own evaluator."""

    def __init__(self, orch, evals, crop_map, cutoff=CUTOFF):
        self.orch, self.evals, self.crop_map, self.cutoff = orch, evals, crop_map, cutoff

    def process_frame(self, frame):
        h, w = frame.shape[:2]
        dets = []
        for name, conf, box in self.orch.detect(frame):
            crop = self.crop_map.get(name)
            if crop is None or conf < self.cutoff:
                continue
            x1, y1, x2, y2 = (int(v) for v in box)
            img = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            if img.size == 0:
                continue
            dets.append(Det(crop, float(conf), tuple(box), self.evals[crop].classify(img)))
        return dets
