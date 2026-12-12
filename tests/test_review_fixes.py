"""Regression tests for the 2026-12-12 review fixes (numerics boundary and coverage, R7-A with variable S,
corpus parsing / signing guards, calibration wrappers, seed fallback)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE / "tools"))
sys.path.insert(0, str(CODE))


# ------------------------------------------------------------------ numerics (§4.4)
def test_reference_failure_boundary_is_integer_exact():
    from tapp.numerics import ref_fail_ok

    def ok_with(n_fail, n=20):
        t = torch.ones(n, dtype=torch.bool)
        t[:n_fail] = False
        return t

    assert float((~ok_with(1)).float().mean()) > 0.05  # the old float test would have failed 1/20
    assert ref_fail_ok(ok_with(0)) and ref_fail_ok(ok_with(1))
    assert not ref_fail_ok(ok_with(2))
    assert not ref_fail_ok(torch.ones(0, dtype=torch.bool))


def _real(n=25, drop=None, small=None):
    g = np.random.default_rng(0)
    out = {}
    for S in (2, 3, 4):
        for M in (7, 15):
            k = f"S{S}_M{M}"
            if k == drop:
                continue
            out[k] = g.random((3 if k == small else n, M, S))
    return out


def test_real_matrix_coverage_is_enforced():
    from tapp.numerics import NumericsInputError, cell_iter, check_real

    check_real(_real(), 20)
    with pytest.raises(NumericsInputError):
        check_real(_real(drop="S3_M7"), 20)
    with pytest.raises(NumericsInputError):
        check_real(_real(small="S4_M15"), 20)
    with pytest.raises(NumericsInputError):
        list(cell_iter({"S3_M7": np.zeros((2, 7, 3))}, 20))
    cells = list(cell_iter(_real(), 20))
    assert len(cells) == 12 and all(C.shape[0] == 20 for *_, C in cells)
    assert {(s, S, M) for s, S, M, _ in cells} == {(s, S, M) for s in ("synthetic", "real")
                                                     for S in (2, 3, 4) for M in (7, 15)}


def test_coverage_counts_96_cells():
    from tapp.numerics import coverage, method_grid

    cells = [{"method": m, "source": s, "S": S, "M": M, "n": 20} for m, _ in method_grid()
             for s in ("synthetic", "real") for S in (2, 3, 4) for M in (7, 15)]
    c = coverage(cells, 20)
    assert c["n_distinct_cells"] == c["expected_cells"] == 96 and c["n_matrices"] == 1920


# ------------------------------------------------------------------ R7-A with variable S (§8.1)
def _p_rows(rng, Nq, n_way, M, S_max, n_stages):
    P = np.zeros((Nq, n_way, M, S_max), np.float32)
    for c in range(n_way):
        s = n_stages[c]
        x = rng.random((Nq, M, s)) + 0.1
        P[:, c, :, :s] = x / x.sum(-1, keepdims=True) / M  # rows sum to 1/M (OT row constraint)
    return P


@pytest.mark.parametrize("order", [(3, 4, 2), (4, 3, 2), (2, 2, 4)])
def test_mixed_stage_width_padding_keeps_entropy(order):
    from tapp import metrics as Mx
    from tapp.evaluation import _open_scores, pad_last

    rng = np.random.default_rng(1)
    Nq, n_way, M = 4, 5, 7
    Ps, ns, fused = [], [], []
    for s_max in order:
        n_stages = rng.integers(2, s_max + 1, n_way)
        n_stages[0] = s_max
        Ps.append(_p_rows(rng, Nq, n_way, M, s_max, n_stages))
        ns.append(n_stages)
        fused.append(rng.normal(size=(Nq, n_way)))
    padded = pad_last(Ps)
    assert {p.shape for p in padded} == {(Nq, n_way, M, max(order))}
    res = {"P": np.stack(padded), "n_stages": np.stack(ns), "fused": np.stack(fused)}
    sc = _open_scores(res, True)
    for e in range(len(order)):
        assert np.allclose(padded[e][..., : Ps[e].shape[-1]], Ps[e])  # valid columns unchanged
        for q in range(Nq):
            c = sc["pred"][e, q]
            ref = Mx.matching_entropy(Ps[e][q, c], int(ns[e][c]))
            assert np.isclose(sc["match_entropy"][e, q], ref)
    assert np.all((sc["match_entropy"] >= -1e-9) & (sc["match_entropy"] <= 1 + 1e-9))


def test_matching_entropy_not_computed_for_non_v1():
    from tapp.evaluation import _open_scores

    res = {"fused": np.zeros((2, 3, 5)), "P": np.zeros((2, 3, 5, 7, 3)), "n_stages": np.full((2, 5), 3)}
    assert "match_entropy" not in _open_scores(res, False)
    with pytest.raises(ValueError):
        _open_scores({"fused": np.zeros((2, 3, 5))}, True)


# ------------------------------------------------------------------ corpus parsing
def test_reply_parsing_rejects_duplicates_empties_and_extras():
    from tapp.corpus_gen import extract_json, validate_llm1, validate_llm2

    with pytest.raises(ValueError):
        extract_json('{"a": {"stages": ["x"]}, "a": {"stages": ["y"]}}')
    assert extract_json('﻿```json\n{"a": 1}\n```') == {"a": 1}
    good = {"k": {"n_stages": 2, "stages": ["one two three four five", "six seven eight nine ten"]}}
    assert validate_llm1(good, ["k"]) == []
    assert validate_llm1({"k": {"n_stages": 2, "stages": ["ok sentence here", "  "]}}, ["k"])
    assert validate_llm1({"k": {"n_stages": 2, "stages": ["ok", 5]}}, ["k"])
    assert validate_llm1({"k": {"n_stages": True, "stages": ["a"]}}, ["k"])
    ref = {"k": ["a", "b"]}
    assert validate_llm2({"k": {"stages": ["x", "y"]}}, ref, ["k"]) == []
    assert any("unexpected keys" in e for e in validate_llm2({"k": {"stages": ["x", "y"]}, "z": {}}, ref, ["k"]))
    assert validate_llm2({"k": {"stages": ["x", ""]}}, ref, ["k"])


class _Seedless(Exception):
    status_code = 400


class _FakeClient:
    def __init__(self, fail):
        self.fail, self.calls = fail, []
        self.chat = self
        self.completions = self

    def create(self, **kw):
        self.calls.append(kw)
        if "seed" in kw and self.fail is not None:
            raise self.fail
        msg = type("m", (), {"content": "{}"})()
        ch = type("c", (), {"message": msg, "finish_reason": "stop"})()
        return type("r", (), {"choices": [ch], "model": "x", "id": "1", "system_fingerprint": None})()


def test_seed_fallback_only_when_seed_is_rejected():
    from gen_corpus import call_llm

    _, info = call_llm(_FakeClient(None), "m", "p")
    assert info["request"]["seed_sent"] is True
    c = _FakeClient(_Seedless("unsupported parameter: seed"))
    _, info = call_llm(c, "m", "p")
    assert info["request"]["seed_sent"] is False and "seed" in info["request"]["seed_fallback_reason"]
    assert len(c.calls) == 2
    with pytest.raises(ConnectionError):
        call_llm(_FakeClient(ConnectionError("network down")), "m", "p")


# ------------------------------------------------------------------ signing guard
def _signable_root(tmp_path, monkeypatch):
    import check_corpus as cc

    clip_file = tmp_path / "clip.pt"
    clip_file.write_bytes(b"weights")
    monkeypatch.setattr(cc.paths, "clip_path", lambda *a, **k: clip_file)
    (tmp_path / "corpus_v").mkdir(exist_ok=True)
    (tmp_path / "corpus_alt").mkdir(exist_ok=True)
    (tmp_path / "raw").mkdir(exist_ok=True)
    files = []
    for d in ("hmdb51", "ssv2"):
        for kind, rel in (("Tv", f"corpus_v/classes_{d}.yml"), ("T0alt", f"corpus_alt/T0_{d}.yml"),
                          ("Tvalt", f"corpus_alt/Tv_{d}.yml")):
            p = tmp_path / rel
            p.write_text(f"{d} {kind}\n", encoding="utf-8")
            files.append((f"{d}/{kind}", p))
    (tmp_path / "raw" / "r.json").write_text("{}", encoding="utf-8")
    items = ["[hmdb51/Tv] pour: direction word 'left' added"]
    rep = {"hard_pass": True, "complete": True, "clip_review": True, "clip_sha256": cc.sha256_file(clip_file),
           "input_sha256": cc.input_hashes(tmp_path, [p for _, p in files]), "review_items": items,
           "results": {k: {"file": str(p), "hard_errors": [], "review": []} for k, p in files}}
    (tmp_path / "corpus_v" / "QC_report.json").write_text(json.dumps(rep), encoding="utf-8")
    (tmp_path / "corpus_v" / "QC_review.md").write_text("# r\n\n- [x] " + items[0] + "\n", encoding="utf-8")
    return cc, rep


def test_sign_requires_complete_clip_checked_unchanged_report(tmp_path, monkeypatch):
    cc, rep = _signable_root(tmp_path, monkeypatch)
    assert cc.sign_problems(tmp_path) == []
    # input replaced after the check
    (tmp_path / "corpus_alt" / "Tv_ssv2.yml").write_text("changed\n", encoding="utf-8")
    assert any("inputs changed" in p for p in cc.sign_problems(tmp_path))
    cc, rep = _signable_root(tmp_path, monkeypatch)
    # single-file report / no CLIP review / unticked item / altered item
    for patch, needle in ((dict(results={"hmdb51/Tv": rep["results"]["hmdb51/Tv"]}, complete=False), "six files"),
                          (dict(clip_review=False), "CLIP")):
        bad = dict(rep, **patch)
        (tmp_path / "corpus_v" / "QC_report.json").write_text(json.dumps(bad), encoding="utf-8")
        assert any(needle in p for p in cc.sign_problems(tmp_path))
    (tmp_path / "corpus_v" / "QC_report.json").write_text(json.dumps(rep), encoding="utf-8")
    md = tmp_path / "corpus_v" / "QC_review.md"
    md.write_text("- [ ] " + rep["review_items"][0] + "\n", encoding="utf-8")
    assert any("not ticked" in p for p in cc.sign_problems(tmp_path))
    md.write_text("- [x] something else\n", encoding="utf-8")
    assert any("differ" in p for p in cc.sign_problems(tmp_path))


# ------------------------------------------------------------------ calibration wrappers
def test_timed_ot_restores_solvers():
    import calibrate
    import tapp.scoring.ot as ot_mod
    import tapp.scoring.sdtw as sd_mod

    orig = (ot_mod.solve, sd_mod.sdtw_score)
    for _ in range(2):
        with calibrate.timed_ot() as acc:
            assert ot_mod.solve is not orig[0] and ot_mod.solve.__wrapped__ is orig[0]
            from tapp.scoring.ot import OTConfig

            ot_mod.solve(torch.rand(2, 7, 3, dtype=torch.float64), OTConfig(lam=0.05, tau=1.0))
            assert acc["t"] > 0
        assert (ot_mod.solve, sd_mod.sdtw_score) == orig


def test_direction_order_swap_is_flagged_against_direct_source():
    from check_corpus import SOURCE_KINDS, review

    k = "pulling something from right to left"
    src = {k: ["Hand grips the object on the right side.", "Hand pulls it from right to left."]}
    swapped = {k: ["Hand grips the object on the left side.", "Hand pulls it from left to right."]}
    kept = {k: ["The hand holds the object at the right.", "It is pulled from right to left."]}
    items = [i for i in review("ssv2", swapped, src, None) if any(w in i for w in SOURCE_KINDS)]
    assert any("direction word order changed" in i for i in items)
    assert not [i for i in review("ssv2", kept, src, None) if "direction" in i]


def test_llm2_prompts_per_step():
    from tapp.corpus_gen import LLM2_PROMPTS, LLM2_PROMPTS_V2, llm2_prompt, prompt_id

    src = {"k": ["Losing balance.", "Falling down."]}
    t0 = llm2_prompt(src, ["k"], "alt-t0")
    tv = llm2_prompt(src, ["k"], "alt-tv")
    assert LLM2_PROMPTS is LLM2_PROMPTS_V2          # v2 restored as the formal prompt (user, 2026-12-12)
    assert "5-18" not in t0 and "close to the length" in t0 and "do not copy" in t0
    assert "5-18 words per sentence is the recommended range" in tv and "close to the length" in tv
    assert "level of generality" not in t0 + tv
    assert '"Losing balance."' in t0 and t0.endswith('stages: ["Losing balance.", "Falling down."]')
    assert prompt_id("tv") == "prompt_v1" and prompt_id("alt-t0") == "prompt_v2_alt_t0"
    assert prompt_id("alt-tv") == "prompt_v2_alt_tv"
    with pytest.raises(KeyError):
        llm2_prompt(src, ["k"], "tv")


def test_stage_repair_prompt_and_merge():
    from tapp.corpus_gen import llm2_repair_prompt, merge_raw, repair_prompt_id

    ref = {"a": ["Raise the hand.", "Move it back and forth."], "b": ["p q", "r s"]}
    before = {"a": ["Lift the hand.", "Swing it side to side."]}
    p = llm2_repair_prompt(ref, before, {"a": [2]}, "alt-tv")
    assert 'rewrite stages: [2]' in p and '"Swing it side to side."' in p and "5-18 words" in p
    assert "Copy every other stage" in p and "5-18" not in llm2_repair_prompt(ref, before, {"a": [2]}, "alt-t0")
    assert repair_prompt_id("alt-t0") == "repair_v1_alt_t0"
    first = {"file": "f00.json", "batch": 0, "keys": ["a", "b"],
             "reply_text": json.dumps({"a": {"stages": before["a"]}, "b": {"stages": ["b1", "b2"]}})}
    fix = {"file": "f91.json", "batch": 91, "keys": ["a"], "repair": {"fix": {"a": [2]}, "before": before},
           "reply_text": json.dumps({"a": {"stages": ["Lift the hand.", "Move it to and fro."]}})}
    stages, problems, where, sup = merge_raw([fix, first], "llm2", ref)
    assert problems == [] and stages["a"] == ["Lift the hand.", "Move it to and fro."]
    assert stages["b"] == ["b1", "b2"] and where["a"] == "f91.json" and sup == {"a": ["f00.json"]}
    # a stage that was not listed must not change
    bad = dict(fix, reply_text=json.dumps({"a": {"stages": ["Raise the hand.", "Move it to and fro."]}}))
    stages, problems, _, _ = merge_raw([first, bad], "llm2", ref)
    assert any("stage(s) [1] changed but not listed" in x for x in problems) and stages["a"] == before["a"]
    # 'before' must be the current merged state
    stale = dict(fix, repair={"fix": {"a": [2]}, "before": {"a": ["old", "older"]}})
    _, problems, _, _ = merge_raw([first, stale], "llm2", ref)
    assert any("'before' differs" in x for x in problems)
    # a second repair of the same class builds on the first one (batch order)
    fix2 = {"file": "f92.json", "batch": 92, "keys": ["a"],
            "repair": {"fix": {"a": [2]}, "before": {"a": ["Lift the hand.", "Move it to and fro."]}},
            "reply_text": json.dumps({"a": {"stages": ["Lift the hand.", "Move it back and forth again."]}})}
    stages, problems, where, sup = merge_raw([fix2, first, fix], "llm2", ref)
    assert problems == [] and stages["a"][1] == "Move it back and forth again."
    assert where["a"] == "f92.json" and sup == {"a": ["f00.json", "f91.json"]}


def test_redo_batch_supersedes_selected_classes_only():
    from tapp.corpus_gen import merge_raw

    ref = {"a": ["x y", "z w"], "b": ["p q", "r s"]}
    first = {"file": "f00.json", "keys": ["a", "b"],
             "reply_text": json.dumps({"a": {"stages": ["a1", "a2"]}, "b": {"stages": ["b1", "b2"]}})}
    redo = {"file": "f90.json", "keys": ["b"], "redo": True, "redo_reason": "narrowed",
            "reply_text": json.dumps({"b": {"stages": ["B1", "B2"]}})}
    stages, problems, where, sup = merge_raw([redo, first], "llm2", ref)   # order does not matter
    assert problems == [] and stages == {"a": ["a1", "a2"], "b": ["B1", "B2"]}
    assert where == {"a": "f00.json", "b": "f90.json"} and sup == {"b": ["f00.json"]}
    dup = dict(redo, redo=False)
    _, problems, _, _ = merge_raw([first, dup], "llm2", ref)
    assert any("not a redo batch" in p for p in problems)
