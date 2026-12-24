"""prepare_crohme 用假 InkML 端到端測試。"""

from PIL import Image

from scripts.prepare_crohme import MAX_TOKENS, Sample, main, split_train_val
from src.data.inkml import load_ink_file
from src.data.render import MAX_HEIGHT, render
from tests.conftest import make_inkml

N_VALID = 40
LONG_LATEX = "+".join("1" * 60)  # 119 個 token 以上的式子
TOO_LONG = "x" * (MAX_TOKENS + 1)


def make_raw(root):
    train, test = root / "TrainINKML", root / "TestEM2014GT"
    for i in range(N_VALID):
        make_inkml(train / f"src{i % 3}" / f"t{i:03d}.inkml", truth=f"$x^{i}$")
    make_inkml(train / "src0" / "long.inkml", truth=LONG_LATEX)
    make_inkml(train / "src0" / "toolong.inkml", truth=TOO_LONG)
    make_inkml(train / "src1" / "bad.inkml", truth=r"\frac{1}{2")
    make_inkml(train / "src1" / "notruth.inkml", truth=None)
    make_inkml(train / "src2" / "noink.inkml", ink=[])
    (train / "src2" / "broken.inkml").write_text("<ink><trace>", encoding="utf-8")
    make_inkml(test / "e0.inkml", truth=r"\frac{a}{b}")
    make_inkml(test / "e1.inkml", truth=r"\frac{1}{2")  # 不合法，test 仍保留
    make_inkml(test / "e2.inkml", ink=[])  # 沒有筆跡，test 仍保留
    make_inkml(test / "e3.inkml", truth=None)  # 讀不到標註，無法評估
    return train, test


def read_tsv(path):
    return [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines()]


def test_end_to_end(tmp_path, capsys):
    train_dir, test_dir = make_raw(tmp_path / "raw")
    out = tmp_path / "processed"
    assert main(["--train", str(train_dir), "--test", str(test_dir), "--out", str(out)]) == 0
    err = capsys.readouterr().err

    train, val, test = (read_tsv(out / f"{s}.tsv") for s in ("train", "val", "test"))
    kept = {f"t{i:03d}" for i in range(N_VALID)} | {"long"}
    assert {i for i, _ in train} | {i for i, _ in val} == kept
    assert not {i for i, _ in train} & {i for i, _ in val}
    # 先切 val（含過長的樣本）再剔除過長的
    _, expected_val = split_train_val([Sample(i, "", []) for i in kept | {"toolong"}])
    assert sorted(i for i, _ in val) == sorted(s.id for s in expected_val if s.id != "toolong")
    assert [i for i, _ in test] == ["e0", "e1", "e2"]
    assert dict(train + val)["t002"] == "x^{2}"  # 已 normalize、去掉 $
    assert dict(test)["e0"] == r"\frac{a}{b}"
    assert [i for i, _ in train] == sorted(i for i, _ in train)

    for reason in ["XML 或座標格式錯誤", "缺少 truth 標註", "沒有筆跡", "標註不合法（剔除）"]:
        assert reason in err
    assert f"token 數 > {MAX_TOKENS}（剔除）" in err and "toolong" in err
    assert "標註不合法（保留，lenient normalize）" in err
    assert "CROHME 2014 應為 8836" in err

    inks = load_ink_file(out / "train_ink.jsonl.gz")
    assert set(inks) == {i for i, _ in train}
    for sample_id, _ in train[:5]:
        with Image.open(out / "train" / f"{sample_id}.png") as img:
            assert img.mode == "L" and img.height <= MAX_HEIGHT
            assert img.tobytes() == render(inks[sample_id]).tobytes()  # PNG 就是筆跡檔的渲染
    with Image.open(out / "test" / "e2.png") as img:
        assert img.getextrema() == (0, 0)


def test_bad_coordinates_keep_test_truth_only(tmp_path):
    train, test = make_raw(tmp_path / "raw")
    for folder, name in [(train, "bad_train"), (test, "bad_test")]:
        (folder / f"{name}.inkml").write_text(
            '<ink><annotation type="truth">$x^2$</annotation><trace>3</trace></ink>',
            encoding="utf-8",
        )
    (test / "broken.inkml").write_text("<ink>", encoding="utf-8")
    out = tmp_path / "out"
    assert main(["--train", str(train), "--test", str(test), "--out", str(out)]) == 0
    for split in ("train", "val"):
        assert "bad_train" not in dict(read_tsv(out / f"{split}.tsv"))
    labels = dict(read_tsv(out / "test.tsv"))
    assert labels["bad_test"] == "x^{2}" and "broken" not in labels
    assert load_ink_file(out / "test_ink.jsonl.gz")["bad_test"] == []
    with Image.open(out / "test/bad_test.png") as img:
        assert img.getbbox() is None


def test_refuses_overwrite_without_force(tmp_path, capsys):
    train_dir, test_dir = make_raw(tmp_path / "raw")
    args = ["--train", str(train_dir), "--test", str(test_dir), "--out", str(tmp_path / "out")]
    assert main(args) == 0
    assert main(args) == 1
    assert "--force" in capsys.readouterr().err
    assert main([*args, "--force"]) == 0


def test_duplicate_ids_rejected(tmp_path, capsys):
    make_inkml(tmp_path / "a" / "same.inkml")
    make_inkml(tmp_path / "b" / "same.inkml")
    make_inkml(tmp_path / "test" / "e0.inkml")
    args = ["--train", str(tmp_path / "a"), str(tmp_path / "b"), "--test", str(tmp_path / "test")]
    assert main([*args, "--out", str(tmp_path / "out")]) == 1
    assert "重複的 id" in capsys.readouterr().err


def test_train_test_overlap_rejected(tmp_path, capsys):
    make_inkml(tmp_path / "train" / "x.inkml")
    make_inkml(tmp_path / "test" / "x.inkml")
    args = ["--train", str(tmp_path / "train"), "--test", str(tmp_path / "test")]
    assert main([*args, "--out", str(tmp_path / "out")]) == 1
    assert "train 與 test 有相同的 id" in capsys.readouterr().err


def test_split_is_deterministic_and_order_independent():
    samples = [Sample(f"s{i:04d}", "x", []) for i in range(8836)]
    train, val = split_train_val(samples)
    train2, val2 = split_train_val(list(reversed(samples)))
    assert [s.id for s in val] == [s.id for s in val2]
    assert len(val) == 442 and len(train) == 8394


def test_fixes_and_redundant_braces(tmp_path, capsys):
    train, test = tmp_path / "train", tmp_path / "test"
    for i in range(20):
        make_inkml(train / f"t{i:02d}.inkml", truth="${x}^{2}$")
    make_inkml(train / "fixme.inkml", truth=r"$M\ltN$")
    make_inkml(train / "stale.inkml", truth="$y$")
    make_inkml(test / "e0.inkml", truth="${a}+{b}$")
    fixes = tmp_path / "fixes.tsv"
    fixes.write_text("# 註解\nfixme\tM\\ltN\tM < N\nstale\tz\tw\n", encoding="utf-8")
    out = tmp_path / "out"
    args = ["--train", str(train), "--test", str(test), "--out", str(out), "--fixes", str(fixes)]
    assert main(args) == 0
    err = capsys.readouterr().err

    labels = dict(read_tsv(out / "train.tsv") + read_tsv(out / "val.tsv"))
    assert labels["fixme"] == "M<N"
    assert labels["stale"] == "y"  # 原始標註不符，不套用
    assert labels["t00"] == "x^{2}"  # 冗餘括號已移除
    assert dict(read_tsv(out / "test.tsv"))["e0"] == "a+b"
    assert "修正表的原始標註不符（未套用）" in err and "套用 1 筆" in err
