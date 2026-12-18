"""Standalone tests for offline DSpark SplitCal fitting, Hybrid Spark simulation, and FP64 Gumbel clamping."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import dspark_cal_fit as cal


def _make_synthetic_passes(n_each: int = 80, seed: int = 42) -> list[cal.TracePass]:
    """Generate mixed greedy (high acceptance) and native T=1.0 sampled (lower acceptance) passes."""
    rng = random.Random(seed)
    passes: list[cal.TracePass] = []
    for i in range(n_each):
        # Greedy stream: raw confidence understates true acceptance slightly
        confs_g = [0.65, 0.60, 0.55, 0.50, 0.45]
        drafts_g = [10, 11, 12, 13, 14]
        serial_g = [
            d if rng.random() < min(0.95, c + 0.15) else d + 100
            for d, c in zip(drafts_g, confs_g)
        ]
        passes.append(
            cal.TracePass(
                slot=0,
                start=i * 5,
                drafts=drafts_g,
                conf=confs_g,
                serial=serial_g,
                noise=[],
                session=i % 4,
            )
        )
        # Sampled T=1.0 top_p=1.0 stream: raw confidence overstates acceptance
        confs_s = [0.75, 0.70, 0.65, 0.60, 0.55]
        drafts_s = [20, 21, 22, 23, 24]
        serial_s = [
            d if rng.random() < max(0.10, c - 0.35) else d + 200
            for d, c in zip(drafts_s, confs_s)
        ]
        passes.append(
            cal.TracePass(
                slot=1,
                start=i * 5,
                drafts=drafts_s,
                conf=confs_s,
                serial=serial_s,
                noise=[7, 1.0, 0, 1.0, 0.0],
                session=i % 4,
            )
        )
    return passes


def test_split_cal_isolates_greedy_and_sampled_regimes():
    sc = cal.SplitCal(cal.FactorCal(5), cal.FactorCal(5))
    for _ in range(40):
        sc.record([0.5, 0.5], keep=3, sampled=False)
        sc.record([0.5, 0.5], keep=1, sampled=True)
    assert sc.factor(0, sampled=False) > 1.5
    assert sc.factor(0, sampled=True) < 0.4
    assert sc.q(0, 0.5, sampled=False) > sc.q(0, 0.5, sampled=True)


def test_is_sampled_and_is_native_t1_classification():
    assert not cal.is_sampled([])
    assert not cal.is_sampled([7, 0.0, 0, 1.0, 0.0])
    assert cal.is_sampled([7, 1.0, 0, 1.0, 0.0])
    assert cal.is_native_t1([7, 1.0, 0, 1.0, 0.0])
    assert not cal.is_native_t1([7, 1.0, 0, 0.95, 0.0])
    assert not cal.is_native_t1([7, 0.7, 20, 1.0, 0.0])


def test_fit_regime_reduces_ece_and_produces_heldout_metrics():
    passes = _make_synthetic_passes(n_each=120, seed=123)
    sampled_only = [p for p in passes if cal.is_sampled(p.noise)]
    report = cal.fit_regime(sampled_only, positions=5, min_samples=20)
    assert report["passes"] == 120
    assert report["temps"][0] is not None
    assert report["ece_platt"][0] is not None and report["ece_raw"][0] is not None
    assert report["ece_platt"][0] <= report["ece_raw"][0]
    assert report["heldout_ece_raw"][0] is not None
    assert report["heldout_ece_temp"][0] is not None
    assert len(report["recommended_temps"]) == 5


def test_simulate_policy_single_vs_split_on_mixed_trace():
    passes = _make_synthetic_passes(n_each=100, seed=7)
    costs = cal.CostTable(verify=cal.DEFAULT_GB10_VERIFY_MS, draft=cal.DEFAULT_GB10_DRAFT_MS)
    single = cal.simulate_policy(passes, costs, split_cal=False, mode="factor")
    split = cal.simulate_policy(passes, costs, split_cal=True, mode="factor")
    assert single["rounds"] == 200
    assert split["rounds"] == 200
    assert split["tok_s"] > 0.0
    assert split["tok_s"] >= single["tok_s"]


def test_cli_reads_jsonl_and_writes_report(tmp_path: Path):
    passes = _make_synthetic_passes(n_each=40, seed=99)
    trace_path = tmp_path / "trace.jsonl"
    out_path = tmp_path / "fit.json"
    lines = [
        json.dumps(
            {
                "slot": p.slot,
                "start": p.start,
                "drafts": p.drafts,
                "conf": p.conf,
                "serial": p.serial,
                "noise": p.noise,
                "session": p.session,
            }
        )
        for p in passes
    ]
    trace_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rc = cal.main([str(trace_path), "--min-samples", "16", "--out", str(out_path)])
    assert rc == 0
    doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert doc["counts"] == {"total": 80, "greedy": 40, "sampled": 40, "native_t1": 40}
    assert set(doc["simulations"]) == {"single_factor", "split_factor", "split_temp_online", "split_temp_fitted"}


def test_concave_verify_table_preserves_measured_entries_and_scales_slopes():
    base = [20.0 + 3.0 * i for i in range(16)]
    ext = cal.concave_verify_table(base, target_rows=64)
    assert len(ext) == 64
    assert ext[:16] == base
    assert math.isclose(ext[16] - ext[15], 3.0 * cal.CONCAVE_HI_SCALE, rel_tol=1e-12)
    assert math.isclose(ext[32] - ext[31], 3.0 * cal.CONCAVE_WIDE_SCALE, rel_tol=1e-12)


def test_hybrid_logistic_prior_and_bayesian_shrinkage():
    agree = cal.ngram_conditional_probs(16, 1, 32, 8)
    disagree = cal.ngram_conditional_probs(16, 0, 32, 8)
    assert len(agree) == 8
    assert agree[0] > disagree[0]
    assert cal.bayes_shrink_probs(agree, acc=0.0, tri=0.0, prior_weight=2.0) == agree
    shrunk = cal.bayes_shrink_probs(agree, acc=0.0, tri=20.0, prior_weight=2.0)
    assert shrunk[0] < 0.15


def test_contains_extend_and_price_contains_tail():
    drafts, extended = cal.contains_extend([10, 11, 12], [10, 11, 12, 13, 14, 15], max_drafts=5)
    assert extended is True
    assert drafts == [10, 11, 12, 13, 14]
    drafts_miss, extended_miss = cal.contains_extend([10, 11, 12], [10, 99, 12, 13], max_drafts=5)
    assert extended_miss is False
    assert drafts_miss == [10, 11, 12]
    verify = [20.0 + 2.0 * i for i in range(16)]
    tail_len = cal.price_contains_tail([0.95] * 10, d_cap=3, verify=verify, rate=0.1)
    assert tail_len > 0


def test_prediction_sentinel_isolates_boundary_and_halts_copy():
    idx = cal.HybridSuffixIndex(n=3)
    idx.seed_prediction([100, 101, 102, 103, 104, 105])
    idx.extend([200, 201, 100, 101, 102])
    drafts, length, agree, copy_m = idx.propose_with_features(count=10, min_match=3)
    assert length == 3
    assert agree == 1
    assert copy_m == 3
    assert drafts == [103, 104, 105]
    # Cross-boundary suffix across prompt end and prediction start must not match
    idx2 = cal.HybridSuffixIndex(n=3)
    idx2.extend([50, 51, 52])
    idx2.seed_prediction([60, 61, 62])
    idx2.extend([51, 52, 60])
    drafts2, length2, _, _ = idx2.propose_with_features(count=5, min_match=3)
    assert drafts2 == []
    assert length2 == 0


def test_fp64_keyed_uniform_clamp_prevents_ieee754_inf_gumbel():
    # Exact SplitMix64 inverse producing key_bits(0, 0, boundary_id) == 0xFFFFFFFFFFFFFFFF
    boundary_id = 0x87BB86890557797F
    assert cal.key_bits(0, 0, boundary_id) == 0xFFFFFFFFFFFFFFFF
    u_raw = cal.keyed_uniform(0, 0, boundary_id, clamp=False)
    u_clamped = cal.keyed_uniform(0, 0, boundary_id, clamp=True)
    assert u_raw == 1.0
    assert u_clamped == 1.0 - 2.0**-53
    assert u_clamped < 1.0
    gumbel = -math.log(-math.log(u_clamped))
    assert math.isfinite(gumbel)
    # Next-largest 53-bit mantissa is bit-identical before and after clamping
    u_prev = float((1 << 53) - 2) * (2.0**-53) + (2.0**-54)
    assert u_prev < 1.0 - 2.0**-53
    assert min(u_prev, 1.0 - 2.0**-53) == u_prev
