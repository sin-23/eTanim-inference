from etanim_inference.grouping import group_burst
from etanim_inference.models import Det


def d(crop="tomato", box=(0, 0, 100, 100), conf=0.8, probs=None):
    return Det(crop, conf, box, probs or {"ripe": 0.2, "underripe": 0.8, "damaged": 0.0})


def test_two_of_five_discarded_three_kept_at8():
    two = [[d()], [d()], [], [], []]
    assert group_burst(two) == []
    three = [[d()], [d()], [d()], [], []]
    assert len(group_burst(three)) == 1


def test_average_and_best_frame_at8():
    f = [[d(conf=0.7, probs={"ripe": 0.6, "underripe": 0.4})],
         [d(conf=0.95, box=(2, 2, 102, 102), probs={"ripe": 0.2, "underripe": 0.8})],
         [d(conf=0.8, probs={"ripe": 0.3, "underripe": 0.7})], [], []]
    g = group_burst(f)[0]
    assert g.frame_index == 1 and g.box == (2, 2, 102, 102) and g.orch_conf == 0.95
    assert g.stage == "underripe" and abs(g.confidence - (0.4 + 0.8 + 0.7) / 3) < 1e-9
    assert g.frames_seen == 3


def test_different_crop_or_far_box_not_grouped():
    f = [[d()], [d(crop="eggplant")], [d(box=(500, 500, 600, 600))]]
    assert group_burst(f) == []


def test_two_fruit_in_one_frame_stay_separate():
    f = [[d(), d(box=(300, 300, 400, 400))] for _ in range(3)]
    assert len(group_burst(f)) == 2
