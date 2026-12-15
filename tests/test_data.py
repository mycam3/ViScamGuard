from scamguard.data import dedup, load_hard, load_real, remove_overlap
from scamguard.synth import generate


def test_real_data_loads():
    t, y = load_real("train")
    assert len(t) == 2394 and set(y) == {0, 1}
    t, y = load_real("test")
    assert len(t) == 597


def test_dedup_and_overlap():
    t, y = dedup(["A b", "a  b!", "c"], [1, 1, 0])
    assert t == ["A b", "c"]
    t, y = remove_overlap(["x y", "z"], [1, 0], ["X Y"])
    assert t == ["z"] and y == [0]


def test_hard_set_balanced():
    _, y = load_hard()
    assert len(y) == 60 and sum(y) == 30


def test_synthetic_split_is_by_template():
    s = generate(n_per_template=5)
    train_tpl = {x.template_id for x in s if x.split in ("train", "val")}
    test_tpl = {x.template_id for x in s if x.split == "test"}
    assert train_tpl and test_tpl and not (train_tpl & test_tpl)


def test_synthetic_is_deterministic():
    assert [x.text for x in generate(n_per_template=3, seed=1)] == [x.text for x in generate(n_per_template=3, seed=1)]
