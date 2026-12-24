"""開發集：fetch_crohme_dev（本機 zip 模擬 range request）與 prepare_crohme_dev。"""

import io
import zipfile

from scripts.fetch_crohme_dev import fetch_dev
from scripts.prepare_crohme_dev import main as prepare_dev
from src.data.inkml import load_ink_file
from tests.conftest import make_inkml
from tests.test_fetch_crohme import LocalFetch

SOURCES = {
    "crohme2016": ("PKG/INKML/val/CROHME2016_test/", 2),
    "crohme2019": ("PKG/INKML/test/CROHME2019_test/", 1),
}


def make_zip(extra=()):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("PKG/README.txt", "x" * 5000)
        zf.writestr("PKG/INKML/val/CROHME2016_test/UN_1_em_0.inkml", "<ink>a</ink>" * 50)
        zf.writestr("PKG/INKML/val/CROHME2016_test/UN_1_em_1.inkml", "<ink>b</ink>" * 50)
        zf.writestr("PKG/INKML/val/CROHME2016_test/sub/skip.inkml", "z")  # 子資料夾不算
        zf.writestr("PKG/INKML/val/CROHME2023_val/other.inkml", "y" * 5000)
        zf.writestr("PKG/INKML/test/CROHME2019_test/ISI_9_em_3.inkml", "<ink>c</ink>" * 50)
        for name in extra:
            zf.writestr(name, "w")
    return buf.getvalue()


def test_fetch_dev_extracts_each_source(tmp_path, capsys):
    data = make_zip()
    assert fetch_dev(LocalFetch(data), len(data), tmp_path, SOURCES) == 0
    assert sorted(p.name for p in (tmp_path / "crohme2016").iterdir()) == [
        "UN_1_em_0.inkml",
        "UN_1_em_1.inkml",
    ]
    assert (tmp_path / "crohme2019" / "ISI_9_em_3.inkml").read_text() == "<ink>c</ink>" * 50
    assert "crohme2016: 2 筆" in capsys.readouterr().out


def test_fetch_dev_rejects_wrong_count_and_bad_names(tmp_path, capsys):
    data = make_zip(extra=["PKG/INKML/test/CROHME2019_test/x.inkml"])
    assert fetch_dev(LocalFetch(data), len(data), tmp_path / "a", SOURCES) == 1
    assert "有 2 個 InkML，應為 1" in capsys.readouterr().err

    bad = {"crohme2019": ("PKG/INKML/test/CROHME2019_test/", 2)}
    data = make_zip(extra=["PKG/INKML/test/CROHME2019_test/a b.inkml"])
    assert fetch_dev(LocalFetch(data), len(data), tmp_path / "b", bad) == 1
    assert "不合法的檔名" in capsys.readouterr().err


def make_raw(root):
    raw = root / "raw"
    make_inkml(raw / "crohme2016" / "UN_1_em_0.inkml", truth=r"$\frac{a}{b}$")
    make_inkml(raw / "crohme2016" / "UN_1_em_1.inkml", truth=r"\frac{1}{2")  # 不合法，保留
    make_inkml(raw / "crohme2016" / "UN_1_em_2.inkml", ink=[])  # 沒有筆跡，保留
    make_inkml(raw / "crohme2019" / "ISI_9_em_3.inkml", truth=r"x\heartsuit")  # OOV
    make_inkml(raw / "crohme2019" / "ISI_9_em_4.inkml", truth="x^{2}")
    crohme = root / "processed"
    crohme.mkdir()
    (crohme / "train.tsv").write_text("t0\tx^{2}\nt1\ty\n", encoding="utf-8")
    return raw, crohme


def test_prepare_dev_end_to_end(tmp_path, capsys):
    raw, crohme = make_raw(tmp_path)
    out = tmp_path / "dev"
    args = ["--raw", str(raw), "--out", str(out), "--crohme", str(crohme)]
    assert prepare_dev(args) == 0
    err = capsys.readouterr().err

    rows = [line.split("\t") for line in (out / "val.tsv").read_text("utf-8").splitlines()]
    assert [i for i, _ in rows] == sorted(i for i, _ in rows)
    assert dict(rows) == {
        "UN_1_em_0": r"\frac{a}{b}",
        "UN_1_em_1": r"\frac{1}{2",
        "UN_1_em_2": "x-1",
        "ISI_9_em_3": r"x\heartsuit",
        "ISI_9_em_4": "x^{2}",
    }
    assert sorted(p.stem for p in (out / "val").glob("*.png")) == sorted(dict(rows))
    assert set(load_ink_file(out / "val_ink.jsonl.gz")) == set(dict(rows))
    assert "標註不合法（保留，lenient normalize）" in err
    assert "應為 1147" in err  # 測試資料的筆數與真正的開發集不同
    assert "含 vocab 以外 token 的樣本：1 筆" in err and r"\heartsuit" in err
    assert "標註出現在 CROHME 2014 train 的樣本：1 筆（20.0%）" in err

    # 已存在時要 --force 才覆寫
    assert prepare_dev(args) == 1
    assert prepare_dev([*args, "--force"]) == 0


def test_prepare_dev_rejects_id_overlap_and_missing_raw(tmp_path, capsys):
    raw, crohme = make_raw(tmp_path)
    (crohme / "test.tsv").write_text("ISI_9_em_4\tx\n", encoding="utf-8")
    args = ["--raw", str(raw), "--out", str(tmp_path / "dev"), "--crohme", str(crohme)]
    assert prepare_dev(args) == 1
    assert "與 CROHME 2014 有相同的 id" in capsys.readouterr().err

    assert prepare_dev(["--raw", str(tmp_path / "nope"), "--out", str(tmp_path / "x")]) == 1
    assert "fetch_crohme_dev" in capsys.readouterr().err
