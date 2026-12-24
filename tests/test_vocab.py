import pytest

from src.data.vocab import EOS_ID, PAD_ID, SOS_ID, SPECIAL_TOKENS, UNK_ID, Vocab

TOKENS = [*SPECIAL_TOKENS, "x", "^", "{", "}", r"\frac"]


def test_special_token_ids():
    assert SPECIAL_TOKENS == ("<pad>", "<sos>", "<eos>", "<unk>")
    assert (PAD_ID, SOS_ID, EOS_ID, UNK_ID) == (0, 1, 2, 3)


def test_encode_maps_oov_to_unk():
    vocab = Vocab(TOKENS)
    assert vocab.encode(["x", "^", r"\alpha", "{"]) == [4, 5, UNK_ID, 6]
    assert vocab.encode([]) == []


def test_decode_strips_special_and_stops_at_eos():
    vocab = Vocab(TOKENS)
    ids = [SOS_ID, 4, 5, UNK_ID, EOS_ID, 6, PAD_ID]
    assert vocab.decode(ids) == ["x", "^", "<unk>"]
    assert vocab.decode(ids, strip_special=False) == [
        "<sos>",
        "x",
        "^",
        "<unk>",
        "<eos>",
        "{",
        "<pad>",
    ]


def test_decode_out_of_range_raises():
    vocab = Vocab(TOKENS)
    with pytest.raises(ValueError):
        vocab.decode([len(TOKENS)])
    with pytest.raises(ValueError):
        vocab.decode([-1])


def test_save_and_load_roundtrip(tmp_path):
    path = tmp_path / "vocab.txt"
    Vocab(TOKENS).save(path)
    assert path.read_bytes() == ("\n".join(TOKENS) + "\n").encode("utf-8")
    loaded = Vocab.from_file(path)
    assert loaded.tokens == TOKENS
    assert len(loaded) == len(TOKENS)
    assert r"\frac" in loaded and r"\alpha" not in loaded


def test_load_crlf_file(tmp_path):
    path = tmp_path / "vocab.txt"
    path.write_bytes(("\r\n".join(TOKENS) + "\r\n").encode("utf-8"))
    assert Vocab.from_file(path).tokens == TOKENS


def test_blank_line_in_middle_raises(tmp_path):
    path = tmp_path / "vocab.txt"
    path.write_text("\n".join([*SPECIAL_TOKENS, "x", "", "y"]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        Vocab.from_file(path)


@pytest.mark.parametrize(
    "tokens",
    [
        ["x", *SPECIAL_TOKENS],
        ["<pad>", "<sos>", "<eos>"],
        [*SPECIAL_TOKENS, "x", "x"],
        [*SPECIAL_TOKENS, ""],
    ],
)
def test_invalid_vocab_raises(tokens):
    with pytest.raises(ValueError):
        Vocab(tokens)
