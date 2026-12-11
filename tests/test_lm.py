"""N-gram LM (pure-Python Kneser-Ney ARPA writer) and the LM-decoding sweep over a trained run."""

import json
import math

import pandas as pd
import pytest
from conftest import CONFIGS, debug_overrides

from vieasr_kd import evaluate, lm_sweep, ngram
from vieasr_kd.config import load_config
from vieasr_kd.train import train

CORPUS = ["xin chào các bạn", "chào các bạn", "các bạn ăn cơm", "xin chào", "ăn cơm đi về", "bạn đi về nhà",
          "người ba ăn cơm", "xin chào người", "các bạn đi"]


def read_arpa(path):
    """{n-gram tuple: (log10 prob, log10 backoff)} of an ARPA file."""
    entries, order = {}, 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("\\") and line.endswith("-grams:"):
            order = int(line[1:line.index("-")])
            continue
        parts = line.split("\t")
        if order and len(parts) >= 2:
            words = tuple(parts[1].split(" "))
            assert len(words) == order
            entries[words] = (float(parts[0]), float(parts[2]) if len(parts) > 2 else 0.0)
    return entries


def prob(entries, history, word):
    """p(word | history) with standard ARPA back-off."""
    if history + (word,) in entries:
        return 10 ** entries[history + (word,)][0]
    if not history:
        return 10 ** entries[("<unk>",)][0]
    bow = 10 ** entries.get(history, (0.0, 0.0))[1]
    return bow * prob(entries, history[1:], word)


@pytest.fixture
def arpa(tmp_path):
    path = tmp_path / "lm.arpa"
    stats = ngram.build_arpa([s.split() for s in CORPUS], path, order=3)
    return path, stats


def test_distributions_sum_to_one(arpa):
    path, stats = arpa
    entries = read_arpa(path)
    vocab = [w for (w,) in (k for k in entries if len(k) == 1) if w != "<s>"]
    assert "<unk>" in vocab and "</s>" in vocab and stats["counts"][0] == len(vocab) + 1   # + <s>
    for history in [(), ("<s>",), ("xin",), ("các", "bạn"), ("<s>", "xin"), ("ăn", "cơm"), ("về", "nhà"),
                    ("bạn", "xin"), ("<unk>",)]:
        assert sum(prob(entries, history, w) for w in vocab) == pytest.approx(1.0, abs=1e-6), history


def test_seen_trigram_beats_backoff(arpa):
    entries = read_arpa(arpa[0])
    assert prob(entries, ("xin", "chào"), "các") > prob(entries, ("xin", "chào"), "cơm")
    assert all(0 < d < 1 for d in arpa[1]["discounts"])


def test_kenlm_reads_the_arpa(arpa):
    kenlm = pytest.importorskip("kenlm")
    path, _ = arpa
    entries = read_arpa(path)
    model = kenlm.Model(str(path))
    sentence = "xin chào các bạn đi về nhà"
    words = ["<s>", *sentence.split(), "</s>"]
    ours = 0.0
    for i in range(1, len(words)):
        ours += math.log10(prob(entries, tuple(words[max(0, i - 2):i]), words[i]))
    assert model.score(sentence, bos=True, eos=True) == pytest.approx(ours, abs=1e-4)


def test_cli_uses_train_split_only(tmp_path):
    rows = [{"split": "train", "text": "Xin chào, các bạn!"}, {"split": "train", "text": None},
            {"split": "valid", "text": "từ chỉ có ở valid"}]
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    ngram.main(["--manifest", str(manifest), "--out", str(tmp_path / "lm.arpa")])
    unigrams = {k[0] for k in read_arpa(tmp_path / "lm.arpa") if len(k) == 1}
    assert {"xin", "chào", "các", "bạn"} <= unigrams and "valid" not in unigrams and "chào," not in unigrams


def test_pure_python_model_matches_arpa_backoff(arpa):
    path, _ = arpa
    entries = read_arpa(path)
    model = ngram.ArpaModel(path)
    assert model.order == 3 and "xin" in model and "zzz" not in model and "<unk>" not in model.words
    for sentence in ["xin chào các bạn đi về nhà", "bạn zzz ăn cơm", "về nhà"]:
        words = ["<s>", *sentence.split(), "</s>"]
        ours = sum(math.log10(prob(entries, tuple(words[max(0, i - 2):i]), words[i])) for i in range(1, len(words)))
        assert model.score(sentence) == pytest.approx(ours, abs=1e-9)
    state = model.begin_state()
    _, state = model.base_score(state, "zzz")
    assert state == ()                                    # an unknown word resets the context, as in KenLM


def test_pure_python_model_matches_kenlm(arpa):
    kenlm = pytest.importorskip("kenlm")
    path, _ = arpa
    ref, ours = kenlm.Model(str(path)), ngram.ArpaModel(path)
    for sentence in ["xin chào các bạn đi về nhà", "bạn zzz ăn cơm", "người ba ăn cơm đi"]:
        assert ours.score(sentence) == pytest.approx(ref.score(sentence, bos=True, eos=True), abs=1e-4)


@pytest.fixture(scope="module")
def scored_run(synthetic_data, tmp_path_factory):
    root = tmp_path_factory.mktemp("lm_runs")
    run = train(load_config(CONFIGS / "teacher_erm.yaml", debug_overrides(synthetic_data, root)))
    evaluate.main(["--run", str(run), "--split", "valid", "--data-root", str(synthetic_data), "--device", "cpu"])
    arpa = root / "lm.arpa"
    ngram.main(["--manifest", str(synthetic_data / "manifest.csv"), "--out", str(arpa)])
    return run, arpa


def test_sweep_end_to_end(synthetic_data, scored_run, tmp_path, monkeypatch):
    run, arpa = scored_run
    monkeypatch.setitem(__import__("sys").modules, "kenlm", None)   # the sweep must not need the KenLM bindings
    out = tmp_path / "sweep"
    lm_sweep.main(["--run", str(run), "--arpa", str(arpa), "--alphas", "0.5", "1.0", "--betas", "0", "1",
                   "--beam-width", "8", "--data-root", str(synthetic_data), "--device", "cpu", "--out", str(out),
                   "--workers", "1"])
    stored = json.loads((run / "eval" / "valid" / "metrics.json").read_text())["wer"]
    res = json.loads((out / "sweep.json").read_text())
    assert res["greedy"]["wer"] == pytest.approx(stored, abs=1e-9) and res["cross_check"]["ok"]
    assert (out / "greedy" / "predictions.jsonl").is_file()
    assert len(res["grid"]) == 4 and res["best"]["dir"] in {g["dir"] for g in res["grid"]}
    for g in res["grid"]:
        m = json.loads((out / g["dir"] / "metrics.json").read_text())
        assert set(m["groups"]) == {"North", "Central", "South"} and m["lm"]["alpha"] == g["alpha"]
        assert (out / g["dir"] / "predictions.jsonl").is_file()


def test_sweep_guards(synthetic_data, scored_run, tmp_path):
    run, arpa = scored_run
    with pytest.raises(SystemExit):
        lm_sweep.main(["--run", str(run), "--arpa", str(arpa), "--split", "test"])
    bad = tmp_path / "bad_run"
    bad.mkdir()
    for name in ["config.yaml", "best"]:
        (bad / name).symlink_to(run / name)
    (bad / "eval" / "valid").mkdir(parents=True)
    (bad / "eval" / "valid" / "metrics.json").write_text(json.dumps({"wer": 0.123456}))
    with pytest.raises(SystemExit, match="cross-check"):
        lm_sweep.main(["--run", str(bad), "--arpa", str(arpa), "--alphas", "0.5", "--betas", "0",
                       "--beam-width", "4", "--data-root", str(synthetic_data), "--device", "cpu",
                       "--out", str(tmp_path / "o"), "--workers", "1"])
    with pytest.raises(SystemExit, match="cross-check"):
        lm_sweep.main(["--run", str(run), "--arpa", str(arpa), "--expect-wer", "0.123456", "--alphas", "0.5",
                       "--betas", "0", "--beam-width", "4", "--data-root", str(synthetic_data), "--device", "cpu",
                       "--out", str(tmp_path / "o2"), "--workers", "1"])
