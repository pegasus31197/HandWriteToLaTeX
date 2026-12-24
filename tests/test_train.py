"""共用訓練框架（src/train/）；沒有 torch 時 skip。"""

import json
import math
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("yaml")
pytest.importorskip("tensorboard")

import yaml  # noqa: E402

from scripts.prepare_crohme import main as prepare  # noqa: E402
from src.train import checkpoint  # noqa: E402
from src.train.registry import build_model  # noqa: E402
from src.train.train import TRAIN_DEFAULTS, load_config, lr_factor, train  # noqa: E402
from tests.conftest import make_inkml  # noqa: E402

SMALL_MODEL = {
    "name": "c",
    "d_model": 32,
    "nhead": 4,
    "num_layers": 1,
    "dim_feedforward": 64,
    "dropout": 0.1,
}


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    root = tmp_path_factory.mktemp("crohme")
    for i in range(20):
        make_inkml(root / "raw" / "train" / f"t{i:02d}.inkml", truth=f"x^{i}+\\frac{{a}}{{b}}")
    make_inkml(root / "raw" / "test" / "e0.inkml", truth="x")
    out = root / "processed"
    args = ["--train", str(root / "raw" / "train"), "--test", str(root / "raw" / "test")]
    assert prepare([*args, "--out", str(out)]) == 0
    return out


def write_config(path, processed, **train_overrides):
    train_cfg = {
        "epochs": 3,
        "batch_size": 4,
        "val_batch_size": 4,
        "num_workers": 0,
        "warmup_steps": 2,
        "log_every": 1,
        "val_max_len": 20,
        **train_overrides,
    }
    config = {"model": SMALL_MODEL, "train": train_cfg, "data": {"root": str(processed)}}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_lr_factor():
    assert lr_factor(0, 10, 100, 0.01) == pytest.approx(0.1)
    assert lr_factor(9, 10, 100, 0.01) == pytest.approx(1.0)
    assert lr_factor(10, 10, 100, 0.01) == pytest.approx(1.0)
    assert lr_factor(55, 10, 100, 0.01) == pytest.approx(0.01 + 0.99 * 0.5)
    assert lr_factor(100, 10, 100, 0.01) == pytest.approx(0.01)
    assert lr_factor(500, 10, 100, 0.01) == pytest.approx(0.01)  # 超過總步數維持最低值
    factors = [lr_factor(s, 10, 100, 0.01) for s in range(10, 101)]
    assert all(a >= b for a, b in zip(factors, factors[1:], strict=False))
    assert not any(math.isnan(f) for f in factors)


def test_load_config_defaults_and_typos(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("model: {name: c}\ntrain: {lr: 0.001}\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg["train"]["lr"] == 0.001
    assert cfg["train"]["seed"] == TRAIN_DEFAULTS["seed"] == 42
    assert cfg["data"] == {"root": "data/processed", "name": "crohme", "val_root": None}
    assert cfg["train"]["init_from"] is None

    path.write_text("model: {name: c}\ntrain: {learning_rate: 0.001}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="learning_rate"):
        load_config(path)
    path.write_text("train: {lr: 0.001}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="model.name"):
        load_config(path)


def test_repo_configs_load():
    cfg = load_config("configs/model_c.yaml")
    assert cfg["model"]["name"] == "c"
    assert cfg["train"]["warmup_steps"] > 0


def test_mathwriting_configs_share_model():
    """預訓練與微調的 model 區段必須與 model_c.yaml 相同，權重才接得上。"""
    base = load_config("configs/model_c.yaml")
    pre = load_config("configs/model_c_mwpt.yaml")
    ft = load_config("configs/model_c_mwft.yaml")
    assert base["model"] == pre["model"] == ft["model"]
    assert pre["data"]["val_root"] == base["data"]["root"]
    assert ft["train"]["init_from"] == "runs/c_mwpt/last.pt"
    assert ft["data"]["root"] == base["data"]["root"]
    # 正則化組合：只差 train 區段的四個鍵與 data.name
    reg = load_config("configs/model_c_mwft_reg.yaml")
    assert reg["model"] == ft["model"]
    changed = {k for k in reg["train"] if reg["train"][k] != ft["train"][k]}
    assert changed == {
        "label_smoothing",
        "weight_decay",
        "decay_norm_bias_embedding",
        "ema_decay",
    }
    assert reg["data"]["root"] == ft["data"]["root"]
    assert reg["data"]["name"] != ft["data"]["name"]
    # mwpt2：預訓練只差資料與 epoch 數；微調除了 init_from 與 data.name 都與 mwft_reg 相同
    pre2 = load_config("configs/model_c_mwpt2.yaml")
    ft2 = load_config("configs/model_c_mwft2.yaml")
    assert pre2["model"] == ft2["model"] == base["model"]
    assert {k for k in pre2["train"] if pre2["train"][k] != pre["train"][k]} == {"epochs"}
    assert pre2["data"]["val_root"] == pre["data"]["val_root"]
    assert ft2["train"]["init_from"] == "runs/c_mwpt2/last.pt"
    assert {k for k in ft2["train"] if ft2["train"][k] != reg["train"][k]} == {"init_from"}
    assert ft2["data"]["root"] == reg["data"]["root"]
    assert ft2["data"]["name"] not in (reg["data"]["name"], ft["data"]["name"])
    # A–C 共用做法（乾淨版）：預訓練只差資料，微調只差 init_from 與 data.name
    pt_c = load_config("configs/model_c_pt.yaml")
    ft_c = load_config("configs/model_c_ft.yaml")
    assert pt_c["model"] == ft_c["model"] == base["model"]
    assert pt_c["train"] == pre["train"]
    assert pt_c["data"]["root"] == "data/mathwriting_clean"
    assert pt_c["data"]["val_root"] == pre["data"]["val_root"]
    assert ft_c["train"]["init_from"] == "runs/c_pt/last.pt"
    assert {k for k in ft_c["train"] if ft_c["train"][k] != reg["train"][k]} == {"init_from"}
    assert ft_c["data"]["root"] == reg["data"]["root"]


def test_build_model_unknown():
    from src.data.vocab import Vocab

    with pytest.raises(ValueError, match="未知的模型"):
        build_model({"name": "z"}, Vocab.from_file("vocab.txt"))


def test_checkpoint_helpers(tmp_path):
    assert checkpoint.best_name("c", "crohme", 37, 0.43214) == "c_crohme_ep37_exp43.21.pt"

    random.seed(1)
    torch.manual_seed(1)
    state = checkpoint.capture_rng()
    expected = (random.random(), torch.rand(3))
    checkpoint.save({"rng": state, "x": torch.arange(3)}, tmp_path / "a.pt")
    loaded = checkpoint.load(tmp_path / "a.pt")
    assert torch.equal(loaded["x"], torch.arange(3))
    assert not (tmp_path / "a.pt.tmp").exists()
    random.random()
    checkpoint.restore_rng(loaded["rng"])
    assert random.random() == expected[0]
    assert torch.equal(torch.rand(3), expected[1])

    torch.save({"model": {}}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="format"):
        checkpoint.load(tmp_path / "other.pt")


def test_train_outputs_and_resume_matches_uninterrupted(processed, tmp_path):
    config = write_config(tmp_path / "c.yaml", processed)

    # 一次跑完 3 個 epoch
    full = tmp_path / "full"
    result = train(config, full, device="cpu")
    assert result["epoch"] == 3
    best = result["best"]
    assert best is not None and (full / best["file"]).exists()
    assert best["file"].startswith("c_crohme_ep") and best["file"].endswith(".pt")
    assert len(list(full.glob("c_crohme_ep*.pt"))) == 1  # 只留最佳的一份
    records = [json.loads(line) for line in (full / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in records] == [1, 2, 3]
    metric_keys = {"exp_rate", "within_1", "within_2", "ser"}
    assert metric_keys | {"unseen_n"} | {f"unseen_{k}" for k in metric_keys} == set(
        records[0]["val"]
    )
    # 測試資料每筆標註都不同，所以 val 全部都是 unseen
    val = records[0]["val"]
    assert val["unseen_n"] == 1 and val["unseen_exp_rate"] == val["exp_rate"]
    assert (full / "config.yaml").exists() and any((full / "tb").iterdir())

    # 最佳模型檔：weights_only 可載入，能重建模型
    saved = checkpoint.load(full / best["file"])
    assert set(saved) == {"format", "model", "config", "epoch", "val"}
    from src.data.vocab import Vocab

    rebuilt = build_model(saved["config"]["model"], Vocab.from_file("vocab.txt"))
    rebuilt.load_state_dict(saved["model"])

    # 已有 last.pt 時沒加 resume 要拒絕
    with pytest.raises(FileExistsError):
        train(config, full, device="cpu")

    # 跑 2 個 epoch 中斷，再續訓 1 個：結果要與一次跑完完全相同
    split = tmp_path / "split"
    assert train(config, split, device="cpu", stop_after=2)["epoch"] == 2
    assert checkpoint.load(split / "last.pt")["epoch"] == 2
    assert train(config, split, device="cpu", resume=True)["epoch"] == 3
    a = checkpoint.load(full / "last.pt")
    b = checkpoint.load(split / "last.pt")
    assert a["step"] == b["step"]
    for k, v in a["model"].items():
        assert torch.equal(v, b["model"][k]), k
    split_records = [
        json.loads(line) for line in (split / "metrics.jsonl").read_text().splitlines()
    ]
    assert [r["loss"] for r in split_records] == [r["loss"] for r in records]


def test_resume_matches_uninterrupted_with_workers(processed, tmp_path):
    # 線上增強的亂數在 DataLoader worker 裡：worker 跨 epoch 沿用時，續訓重建 worker 後
    # 增強與打亂順序都會和一次跑完不同
    config = write_config(tmp_path / "c.yaml", processed, num_workers=2)
    full, split = tmp_path / "full", tmp_path / "split"
    train(config, full, device="cpu")
    train(config, split, device="cpu", stop_after=2)
    train(config, split, device="cpu", resume=True)
    a, b = checkpoint.load(full / "last.pt"), checkpoint.load(split / "last.pt")
    for k, v in a["model"].items():
        assert torch.equal(v, b["model"][k]), k


def test_resume_rejects_changed_model(processed, tmp_path):
    config = write_config(tmp_path / "c.yaml", processed, epochs=1)
    train(config, tmp_path / "run", device="cpu")
    changed = yaml.safe_load(config.read_text())
    changed["model"]["d_model"] = 64
    changed["train"]["epochs"] = 2
    config.write_text(yaml.safe_dump(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="model"):
        train(config, tmp_path / "run", device="cpu", resume=True)
    with pytest.raises(FileNotFoundError):
        train(config, tmp_path / "nothing", device="cpu", resume=True)


def test_preflight_runs_on_cpu(processed, tmp_path, capsys):
    from src.train.preflight import main as preflight

    config = write_config(tmp_path / "c.yaml", processed)
    args = ["--config", str(config), "--device", "cpu", "--batch-sizes", "2"]
    args += ["--steps", "1", "--throughput-samples", "8", "--val-samples", "2"]
    assert preflight(args) == 0
    out = capsys.readouterr().out
    assert "開訓前檢查摘要" in out
    assert "！應為 8,392" in out  # 測試資料只有 19 筆 train
    assert "推估 3 個 epoch" in out


def test_score_checkpoint_on_test_split(processed, tmp_path):
    from src.train.score_checkpoint import main as score_main
    from src.train.score_checkpoint import score_checkpoint

    cfg = write_config(tmp_path / "c.yaml", processed, epochs=1)
    result = train(cfg, tmp_path / "run", device="cpu")
    best = tmp_path / "run" / result["best"]["file"]
    r = score_checkpoint(best, split="test", device="cpu", num_workers=0, max_len=10)
    assert r["n"] == 1  # test 一律不剔除
    assert set(r["metrics"]) >= {"exp_rate", "within_1", "within_2", "ser"}
    rows = (tmp_path / "run" / f"{best.stem}_test_greedy.tsv").read_text("utf-8").splitlines()
    assert len(rows) == 1 and rows[0].split("\t")[:2] == ["e0", "x"]
    assert sum(b["n"] for b in r["by_length"]) == 1
    assert r["unseen"]["n"] == 1  # test 的 "x" 不在 train 裡
    args = ["--checkpoint", str(best), "--device", "cpu", "--num-workers", "0", "--max-len", "10"]
    assert score_main([*args, "--split", "val", "--out", str(tmp_path / "v.tsv")]) == 0
    assert (tmp_path / "v.tsv").exists()
    r5 = score_checkpoint(best, split="test", device="cpu", num_workers=0, max_len=10, beam_size=3)
    assert r5["tsv"].endswith(f"{best.stem}_test_beam3.tsv") and r5["n"] == 1


def test_evaluate_unseen_subset(processed):
    from torch.utils.data import DataLoader

    from src.data.dataset import CrohmeDataset, collate
    from src.data.vocab import Vocab
    from src.train.train import evaluate

    vocab = Vocab.from_file("vocab.txt")
    torch.manual_seed(0)
    model = build_model(SMALL_MODEL, vocab)
    ds = CrohmeDataset(processed, "train", vocab)
    loader = DataLoader(ds, batch_size=8, collate_fn=collate)
    labels = [latex for _, latex in ds.rows]
    m = evaluate(model, loader, torch.device("cpu"), amp=False, max_len=5, seen=set(labels[:5]))
    assert m["unseen_n"] == len(labels) - 5
    assert 0 <= m["unseen_exp_rate"] <= 1
    m = evaluate(model, loader, torch.device("cpu"), amp=False, max_len=5, seen=set(labels))
    assert m["unseen_n"] == 0 and "unseen_exp_rate" not in m
    assert "unseen_n" not in evaluate(model, loader, torch.device("cpu"), amp=False, max_len=5)


def test_init_from_and_val_root(processed, tmp_path):
    """init_from 只載入權重；val_root 讓 val 從另一個資料夾讀。"""
    pre = train(write_config(tmp_path / "pre.yaml", processed, epochs=1), tmp_path / "pre")
    init_path = tmp_path / "pre" / pre["best"]["file"]

    # lr = 0、weight decay = 0：參數不會動，last.pt 的參數應與 init_from 相同
    other = tmp_path / "other"
    other.mkdir()
    (other / "val.tsv").write_text((processed / "val.tsv").read_text("utf-8"), "utf-8")
    (other / "val_ink.jsonl.gz").write_bytes((processed / "val_ink.jsonl.gz").read_bytes())
    for png in (processed / "val").glob("*.png"):
        (other / "val").mkdir(exist_ok=True)
        (other / "val" / png.name).write_bytes(png.read_bytes())
    config = write_config(
        tmp_path / "ft.yaml",
        processed,
        epochs=1,
        lr=0.0,
        weight_decay=0.0,
        init_from=str(init_path),
    )
    cfg = yaml.safe_load(config.read_text("utf-8"))
    cfg["data"]["val_root"] = str(other)
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    train(config, tmp_path / "ft", device="cpu")

    init = checkpoint.load(init_path)["model"]
    last = checkpoint.load(tmp_path / "ft" / "last.pt")["model"]
    from src.data.vocab import Vocab

    names = {
        n for n, _ in build_model(SMALL_MODEL, Vocab.from_file("vocab.txt")).named_parameters()
    }
    for name in names:
        assert torch.equal(init[name], last[name]), name


def test_param_groups_skip_norm_bias_embedding():
    from torch import nn

    from src.data.vocab import Vocab
    from src.train.train import param_groups

    model = build_model(SMALL_MODEL, Vocab.from_file("vocab.txt"))
    decay, no_decay = param_groups(model, 0.05)
    assert decay["weight_decay"] == 0.05 and no_decay["weight_decay"] == 0.0
    ids = [id(p) for p in decay["params"] + no_decay["params"]]
    assert sorted(ids) == sorted(id(p) for p in model.parameters())  # 每個參數剛好一組
    no_decay_ids = {id(p) for p in no_decay["params"]}
    for m in model.modules():
        if isinstance(m, (nn.LayerNorm, nn.BatchNorm2d, nn.Embedding)):
            assert all(id(p) in no_decay_ids for p in m.parameters(recurse=False)), m
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            assert id(m.weight) not in no_decay_ids, m
            if m.bias is not None:
                assert id(m.bias) in no_decay_ids, m


def test_ema_update():
    from torch import nn

    from src.train.ema import EMA

    model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
    ema = EMA(model, 0.9)
    assert ema.current_decay(0) == 0.1 and ema.current_decay(10**6) == 0.9
    before = {k: v.clone() for k, v in ema.state_dict().items()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    model(torch.randn(4, 2))  # 更新 BatchNorm 的 running stats 與 num_batches_tracked
    ema.update(model, 10**6)
    for k, v in ema.state_dict().items():
        m = model.state_dict()[k]
        if v.is_floating_point():
            assert torch.allclose(v, 0.9 * before[k] + 0.1 * m), k
        else:
            assert torch.equal(v, m), k
    assert all(not p.requires_grad for p in ema.module.parameters())
    with pytest.raises(ValueError):
        EMA(model, 1.0)


def test_train_with_ema_resume_and_init_from(processed, tmp_path):
    reg = {
        "ema_decay": 0.9,
        "decay_norm_bias_embedding": False,
        "weight_decay": 0.05,
        "label_smoothing": 0.1,
    }
    config = write_config(tmp_path / "c.yaml", processed, **reg)

    # 中斷後續訓，model 與 EMA 權重都要與一次跑完完全相同
    full, split = tmp_path / "full", tmp_path / "split"
    train(config, full, device="cpu")
    train(config, split, device="cpu", stop_after=2)
    train(config, split, device="cpu", resume=True)
    a, b = checkpoint.load(full / "last.pt"), checkpoint.load(split / "last.pt")
    for key in ("model", "ema"):
        for k, v in a[key].items():
            assert torch.equal(v, b[key][k]), (key, k)
    assert len(a["optimizer"]["param_groups"]) == 2
    assert any(not torch.equal(v, a["model"][k]) for k, v in a["ema"].items())

    # 只跑 1 個 epoch：best 檔（epoch 1）的 model 就是 last.pt 的 EMA 權重
    one = tmp_path / "one"
    result = train(config, one, device="cpu", epochs=1)
    best = checkpoint.load(one / result["best"]["file"])
    last = checkpoint.load(one / "last.pt")
    assert set(best) == {"format", "model", "config", "epoch", "val"}
    for k, v in last["ema"].items():
        assert torch.equal(v, best["model"][k]), k

    # init_from 遇到有 EMA 的 last.pt 時載入 EMA 權重（lr = 0，參數不會動）
    ft = write_config(
        tmp_path / "ft.yaml",
        processed,
        epochs=1,
        lr=0.0,
        weight_decay=0.0,
        init_from=str(one / "last.pt"),
    )
    train(ft, tmp_path / "ft", device="cpu")
    after = checkpoint.load(tmp_path / "ft" / "last.pt")
    assert "ema" not in after
    from src.data.vocab import Vocab

    model = build_model(SMALL_MODEL, Vocab.from_file("vocab.txt"))
    for name, _ in model.named_parameters():
        assert torch.equal(after["model"][name], last["ema"][name]), name


def test_score_checkpoint_ema_and_other_data_root(processed, tmp_path):
    """last.pt 有 EMA 時用 EMA 權重；在別的資料夾（開發集）評分時，unseen 仍以訓練資料為準。"""
    from src.train.score_checkpoint import score_checkpoint

    config = write_config(tmp_path / "c.yaml", processed, epochs=1, ema_decay=0.9)
    train(config, tmp_path / "run", device="cpu")
    dev = tmp_path / "crohme_dev"  # 只有 val、沒有 train.tsv，與開發集相同
    dev.mkdir()
    (dev / "val.tsv").write_text((processed / "test.tsv").read_text("utf-8"), "utf-8")
    (dev / "val_ink.jsonl.gz").write_bytes((processed / "test_ink.jsonl.gz").read_bytes())
    (dev / "val").mkdir()
    for png in (processed / "test").glob("*.png"):
        (dev / "val" / png.name).write_bytes(png.read_bytes())

    last = tmp_path / "run" / "last.pt"
    r = score_checkpoint(last, split="val", data_root=dev, device="cpu", num_workers=0, max_len=10)
    assert r["weights"] == "ema" and r["n"] == 1
    assert r["unseen_ref"] == str(processed / "train.tsv") and r["unseen"]["n"] == 1
    assert r["tsv"] == str(tmp_path / "run" / "last_crohme_dev_val_greedy.tsv")


def test_score_and_time_respect_val_root(processed, tmp_path):
    from src.data.vocab import Vocab
    from src.train.score_checkpoint import resolve_data_root, score_checkpoint
    from src.train.time_inference import time_inference

    # 預訓練目錄不含 val；unseen 仍須以預訓練的 train.tsv 比對。
    root = tmp_path / "pretrain"
    root.mkdir()
    (root / "train.tsv").write_bytes((processed / "train.tsv").read_bytes())
    data = {"root": str(root), "val_root": str(processed)}
    cfg = {"data": data, "model": SMALL_MODEL, "train": {}}
    model = build_model(SMALL_MODEL, Vocab.from_file("vocab.txt"))
    path = tmp_path / "best.pt"
    checkpoint.save({"config": cfg, "model": model.state_dict()}, path)
    r = score_checkpoint(path, split="val", device="cpu", num_workers=0, max_len=2)
    assert r["n"] == 1 and r["unseen_ref"] == str(root / "train.tsv")
    r = time_inference(path, split="val", threads=torch.get_num_threads(), warmup=0, max_len=2)
    assert r["n"] == 1
    assert resolve_data_root(data, "val", tmp_path) == tmp_path
    assert resolve_data_root(data, "train") == resolve_data_root(data, "test") == root
    assert resolve_data_root({"root": str(root)}, "val") == root


def test_time_inference(processed, tmp_path, capsys):
    from src.train.time_inference import main as time_main
    from src.train.time_inference import time_inference

    cfg = write_config(tmp_path / "c.yaml", processed, epochs=1)
    result = train(cfg, tmp_path / "run", device="cpu")
    best = tmp_path / "run" / result["best"]["file"]
    threads = torch.get_num_threads()
    try:
        r = time_inference(best, split="test", max_len=10, threads=2, warmup=3)
        assert r["n"] == 1 and r["threads"] == 2
        assert 0 < r["median_ms"] <= r["max_ms"] and r["mean_ms"] > 0
        assert r["tsv"].endswith(f"{best.stem}_test_time_beam5.tsv")
        rows = (tmp_path / "run" / f"{best.stem}_test_time_beam5.tsv").read_text("utf-8")
        sample_id, n_tokens, ms = rows.splitlines()[0].split("\t")
        assert sample_id == "e0" and 0 <= int(n_tokens) <= 10 and float(ms) > 0
        out = tmp_path / "t.tsv"
        args = ["--checkpoint", str(best), "--split", "train", "--beam", "1", "--limit", "2"]
        assert time_main([*args, "--max-len", "10", "--threads", "1", "--out", str(out)]) == 0
        assert len(out.read_text("utf-8").splitlines()) == 2
        printed = capsys.readouterr().out
        assert "greedy" in printed and "只量了前面幾筆" in printed
    finally:
        torch.set_num_threads(threads)
