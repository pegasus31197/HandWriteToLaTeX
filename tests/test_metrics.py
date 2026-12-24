"""評估指標測試。SER 的分子、分母用手算的小例子驗證。"""

import pytest

from src.eval.metrics import (
    compute_metrics,
    edit_distance,
    exp_rate,
    ser,
    to_tokens,
    within_k,
)

# 手算例子（token 以空白分隔，皆為 normalize + tokenize 之後）：
#
# | # | 標註 ref        | ref tokens                 | 預測 pred      | pred tokens       | 距離 |
# |---|-----------------|----------------------------|----------------|-------------------|------|
# | 1 | x^2             | x ^ { 2 }            (5)   | x^{2}          | x ^ { 2 }         | 0    |
# | 2 | \frac{a}{b}     | \frac { a } { b }    (7)   | \frac{a}{c}    | \frac { a } { c } | 1    |
# | 3 | a+b             | a + b                (3)   | a-b+c          | a - b + c         | 3    |
# | 4 | \alpha\beta     | \alpha \beta         (2)   | \beta\alpha    | \beta \alpha      | 2    |
#
# 第 3 筆：pred 比 ref 多 2 個 token，至少要刪 2 個；刪 2 個後無法剩下 a + b，所以是 3。
# 分子 Σ 距離 = 0 + 1 + 3 + 2 = 6；分母 Σ 標註 token = 5 + 7 + 3 + 2 = 17。
REFS = ["x^2", r"\frac{a}{b}", "a+b", r"\alpha\beta"]
PREDS = ["x^{2}", r"\frac{a}{c}", "a-b+c", r"\beta\alpha"]


def test_hand_computed_tokens():
    assert [len(to_tokens(r)) for r in REFS] == [5, 7, 3, 2]
    assert [
        edit_distance(to_tokens(p), to_tokens(r)) for p, r in zip(PREDS, REFS, strict=True)
    ] == [
        0,
        1,
        3,
        2,
    ]


def test_ser_hand_computed():
    assert ser(PREDS, REFS) == pytest.approx(6 / 17)


def test_exp_rate_and_within_k_hand_computed():
    assert exp_rate(PREDS, REFS) == pytest.approx(1 / 4)
    assert within_k(PREDS, REFS, 1) == pytest.approx(2 / 4)
    assert within_k(PREDS, REFS, 2) == pytest.approx(3 / 4)
    assert within_k(PREDS, REFS, 3) == pytest.approx(4 / 4)


def test_compute_metrics_matches_individual_functions():
    assert compute_metrics(PREDS, REFS) == pytest.approx(
        {"exp_rate": 1 / 4, "within_1": 2 / 4, "within_2": 3 / 4, "ser": 6 / 17}
    )


def test_ser_is_corpus_level_not_mean_of_ratios():
    # 逐筆比例的平均是 (1/1 + 0/9) / 2 = 0.5；corpus-level 是 1 / 10 = 0.1。
    refs = ["a", "123456789"]
    preds = ["b", "123456789"]
    assert ser(preds, refs) == pytest.approx(1 / 10)


def test_metrics_normalize_both_sides():
    refs = [r"\left( x^2 \right)", r"\frac12", r"\mathrm{sin} x"]
    preds = ["( x ^ { 2 } )", r"\dfrac{1}{2}", r"\sin x"]
    assert exp_rate(preds, refs) == 1.0
    assert ser(preds, refs) == 0.0


def test_different_oov_tokens_are_not_equal():
    assert exp_rate([r"\foo"], [r"\bar"]) == 0.0
    assert ser([r"\foo"], [r"\bar"]) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("a", "b", "dist"),
    [
        ([], [], 0),
        (["x"], [], 1),
        ([], ["x", "y"], 2),
        (list("kitten"), list("sitting"), 3),
        (["a", "b"], ["b", "a"], 2),
        ([r"\alpha", "x"], [r"\alpha", "x"], 0),
    ],
)
def test_edit_distance(a, b, dist):
    assert edit_distance(a, b) == dist
    assert edit_distance(b, a) == dist


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        ser(["a"], ["a", "b"])


def test_empty_input_raises():
    with pytest.raises(ValueError):
        exp_rate([], [])


def test_single_string_raises():
    with pytest.raises(TypeError):
        exp_rate("x", "x")


def test_zero_reference_tokens_raises():
    with pytest.raises(ValueError):
        exp_rate([""], [" "])
    with pytest.raises(ValueError):
        within_k(["a", ""], ["", " "], 1)
    with pytest.raises(ValueError):
        ser(["a"], [""])
    with pytest.raises(ValueError):
        compute_metrics(["a"], [" "])


def test_within_k_negative_raises():
    with pytest.raises(ValueError):
        within_k(["a"], ["a"], -1)


def test_empty_prediction_counts_as_deleting_everything():
    assert ser([""], ["a+b"]) == pytest.approx(1.0)
    assert exp_rate([""], ["a+b"]) == 0.0
