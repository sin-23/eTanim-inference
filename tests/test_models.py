import numpy as np
import pytest
from etanim_inference.models import build_crop_map, Pipeline, StartupError

EV = ["damaged", "ripe", "underripe"]
ORCH = ["Bellpepper", "Tomato", "eggplant"]
GOOD = {"tomato": EV, "eggplant": EV, "bell_pepper": EV}


def test_crop_map_at2():
    m = build_crop_map(ORCH, GOOD)
    assert m == {"Bellpepper": "bell_pepper", "Tomato": "tomato", "eggplant": "eggplant"}


def test_missing_evaluator_refuses_at2():
    with pytest.raises(StartupError, match="bell_pepper"):
        build_crop_map(ORCH, {"tomato": EV, "eggplant": EV})


def test_wrong_classes_refuses_at2():
    bad = dict(GOOD, tomato=["ripe", "unripe", "damaged"])
    with pytest.raises(StartupError, match="tomato"):
        build_crop_map(ORCH, bad)


def test_unknown_orch_name_refuses():
    with pytest.raises(StartupError, match="okra"):
        build_crop_map(["okra"], GOOD)


class Orch:
    def __init__(self, boxes): self.boxes = boxes
    def detect(self, frame): return self.boxes


class Ev:
    def __init__(self, label): self.label, self.n = label, 0
    def classify(self, img):
        self.n += 1
        return {"damaged": 0.1, "ripe": 0.1, "underripe": 0.1, self.label: 0.7}


def test_cutoff_and_routing_at10():
    frame = np.zeros((200, 200, 3), np.uint8)
    boxes = [("Tomato", 0.69, (0, 0, 50, 50)), ("Tomato", 0.70, (60, 60, 120, 120)),
             ("Bellpepper", 0.95, (100, 100, 150, 150))]
    evs = {"tomato": Ev("ripe"), "eggplant": Ev("ripe"), "bell_pepper": Ev("damaged")}
    p = Pipeline(Orch(boxes), evs, build_crop_map(ORCH, GOOD))
    dets = p.process_frame(frame)
    assert [(d.crop, d.conf) for d in dets] == [("tomato", 0.70), ("bell_pepper", 0.95)]
    assert evs["tomato"].n == 1 and evs["bell_pepper"].n == 1 and evs["eggplant"].n == 0
    assert dets[0].probs["ripe"] == 0.7 and dets[1].probs["damaged"] == 0.7
