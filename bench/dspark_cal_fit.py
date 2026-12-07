#!/usr/bin/env python3
"""Offline sampling-aware DSpark calibration fitter and Hybrid Spark copy-draft simulator for DeepSeek-V4.1-Flash.

Standard library only. Reads JSONL pass traces, splits greedy (T=0) vs sampled (T>0, including native
T=1.0 top_p=1.0) regimes, fits per-position sequential temperature and Platt calibrators, computes raw
and held-out ECE, and replays single-bucket vs SplitCal depth policies against measured GB10 verify/draft
cost tables. Also provides pure reference helpers for 32/64-row Hybrid Spark copy-draft pricing,
OpenAI prediction sentinel isolation, and FP64 keyed-uniform boundary verification.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Q_MIN = 0.01
Q_MAX = 0.995
CAL_DECAY = 0.97
CAL_PRIOR = 2.0
FACTOR_MIN = 0.2
FACTOR_MAX = 3.0
TEMP_WINDOW = 512
TEMP_REFIT = 8
TEMP_MIN_N = 32
TEMP_RIDGE = 4.0
TEMP_STEPS = 4
A_MIN = 0.25
A_MAX = 4.0

# Representative external 3x NVIDIA GB10 (TP=3) verify/draft cost table (ms) used as a fallback
# when --costs is omitted. Pass --costs with a local calibration JSON for 2x DGX Spark (TP=2) runs.
DEFAULT_GB10_VERIFY_MS = (
    21.847, 25.940, 30.839, 34.536, 39.712, 43.139, 44.377, 47.558,
    56.223, 58.550, 58.994, 61.273, 66.077, 67.815, 69.581, 70.582,
)
DEFAULT_GB10_DRAFT_MS = 3.157

VBASE = 1 << 24
PREDICTION_SENTINEL = VBASE + 1
HYBRID_MAX_ROWS = 32
HYBRID_WIDE_MAX_ROWS = 64
CONCAVE_KNEE_1 = 16
CONCAVE_KNEE_2 = 32
CONCAVE_HI_SCALE = 0.65
CONCAVE_WIDE_SCALE = 0.50
HYBRID_EXTEND_MAX = 256
SUFFIX_CANDIDATES = 64

# Cohere Hybrid Spark (arXiv:2611.05611 Eq. 1) logistic prior coefficients.
_BETA_15 = (
    -0.220, 0.210, 0.360, 0.460, 0.530,
    0.585, 0.630, 0.670, 0.700, 0.725,
    0.748, 0.768, 0.785, 0.799, 0.811,
)
_W_FIRST = -0.0893
_W_REST = -0.0001
_DELTA_AGREE = 1.2455
_L_FIRST = 1.1998
_L_REST = 0.1322
_KAPPA_FIRST = 2.0118
_KAPPA_REST = 1.8333

_U64_MASK = (1 << 64) - 1


def _logit(p: float) -> float:
    clamped = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(clamped / (1.0 - clamped))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def splitmix64_mix(v: int) -> int:
    """Exact 64-bit SplitMix64 finalizer matching TensorFold's keyed sampler."""
    x = int(v) & _U64_MASK
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & _U64_MASK
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & _U64_MASK
    return (x ^ (x >> 31)) & _U64_MASK


def key_bits(seed: int, position: int, token_id: int) -> int:
    """SplitMix64 key bits for (seed, position, token_id)."""
    base = splitmix64_mix(
        splitmix64_mix((int(seed) + 0x9E3779B97F4A7C15) & _U64_MASK)
        ^ ((int(position) * 0xD1B54A32D192ED03) & _U64_MASK)
    )
    return splitmix64_mix(base ^ (int(token_id) & _U64_MASK))


def keyed_uniform(seed: int, position: int, token_id: int, *, clamp: bool = True) -> float:
    """FP64 uniform draw from top 53 bits; clamp=True prevents IEEE-754 tie-to-even rounding to 1.0."""
    x = key_bits(seed, position, token_id)
    u = float(x >> 11) * (2.0**-53) + (2.0**-54)
    return min(u, 1.0 - 2.0**-53) if clamp else u


@dataclass
class TracePass:
    """One verified DSpark pass record loaded from a JSONL trace."""

    slot: int
    start: int
    drafts: list[int]
    conf: list[float]
    serial: list[int]
    noise: list[Any]
    session: int = 0
    k: int = 0


@dataclass(frozen=True)
class CostTable:
    """Per-row verify latency table (ms) and per-round DSpark pass latency (ms)."""

    verify: tuple[float, ...]
    draft: float

    def window_ms(self, rows: int) -> float:
        idx = max(0, min(int(rows) - 1, len(self.verify) - 1))
        return float(self.verify[idx])


def load_passes(path: Path) -> list[TracePass]:
    """Load DSpark passes from a JSONL trace file."""
    out: list[TracePass] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        out.append(
            TracePass(
                slot=int(row.get("slot", 0)),
                start=int(row.get("start", idx)),
                drafts=[int(t) for t in row["drafts"]],
                conf=[float(c) for c in row["conf"]],
                serial=[int(t) for t in row["serial"]],
                noise=list(row.get("noise") or []),
                session=int(row.get("session", 0)),
                k=int(row.get("k", len(row["drafts"]))),
            )
        )
    return out


def is_sampled(noise: Sequence[Any]) -> bool:
    """True when the pass ran with stochastic sampling (temperature > 0)."""
    return bool(noise) and len(noise) >= 2 and float(noise[1]) > 0.0


def is_native_t1(noise: Sequence[Any]) -> bool:
    """True for DeepSeek-V4.1's native T=1.0, top_p=1.0, top_k=0 sampling regime."""
    if len(noise) < 4:
        return False
    temp = float(noise[1])
    top_k = int(noise[2])
    top_p = float(noise[3])
    min_p = float(noise[4]) if len(noise) >= 5 else 0.0
    return abs(temp - 1.0) <= 1e-6 and top_k == 0 and abs(top_p - 1.0) <= 1e-6 and abs(min_p) <= 1e-6


def fit_logistic(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    bias: bool,
    a: float = 1.0,
    b: float = 0.0,
    ridge: float = TEMP_RIDGE,
    steps: int = TEMP_STEPS,
) -> tuple[float, float]:
    """Damped Newton fit on logistic loss + ridge/2 * ((a - 1)^2 + b^2)."""
    for _ in range(steps):
        ga, gb = ridge * (a - 1.0), ridge * b
        haa, hab, hbb = ridge, 0.0, ridge
        for x, y in zip(xs, ys):
            p = _sigmoid(a * x + b)
            r = p - y
            w = p * (1.0 - p)
            ga += r * x
            gb += r
            haa += w * x * x
            hab += w * x
            hbb += w
        if bias:
            det = haa * hbb - hab * hab
            if det <= 1e-12:
                break
            da = (hbb * ga - hab * gb) / det
            db = (haa * gb - hab * ga) / det
        else:
            da = ga / haa
            db = 0.0
        a = min(max(a - da, A_MIN), A_MAX)
        b = b - db if bias else 0.0
    return a, b


class FactorCal:
    """Per-position decayed kept / summed-confidence calibrator matching TensorFold's calib.Calibration."""

    def __init__(self, positions: int) -> None:
        self.kept = [0.0] * positions
        self.prob = [0.0] * positions

    def factor(self, j: int) -> float:
        at = min(j, len(self.kept) - 1)
        return min(max((self.kept[at] + CAL_PRIOR) / (self.prob[at] + CAL_PRIOR), FACTOR_MIN), FACTOR_MAX)

    def q(self, j: int, p: float) -> float:
        return min(max(float(p), 0.0) * self.factor(j), Q_MAX)

    def record(self, probs: Sequence[float], keep: int) -> None:
        for j, p in enumerate(probs[: len(self.kept)]):
            if j >= keep:
                break
            self.kept[j] = self.kept[j] * CAL_DECAY + (1.0 if j + 1 < keep else 0.0)
            self.prob[j] = self.prob[j] * CAL_DECAY + max(float(p), 0.0)


class TempCal:
    """Per-position sequential temperature / Platt calibrator (online or fixed temperatures)."""

    def __init__(self, positions: int, mode: str = "temp", temps: Sequence[float] | None = None) -> None:
        self.mode = mode
        self.fixed = temps is not None
        if self.fixed and temps is not None:
            padded = list(temps) + [temps[-1]] * max(0, positions - len(temps))
            self.ab = [(1.0 / float(t), 0.0) for t in padded[:positions]]
        else:
            self.ab = [(1.0, 0.0)] * positions
        self.pairs: list[deque[tuple[float, float]]] = [deque(maxlen=TEMP_WINDOW) for _ in range(positions)]
        self.n = [0] * positions

    def factor(self, j: int) -> float:
        return self.ab[min(j, len(self.ab) - 1)][0]

    def q(self, j: int, p: float) -> float:
        a, b = self.ab[min(j, len(self.ab) - 1)]
        return min(_sigmoid(a * _logit(p) + b), Q_MAX)

    def record(self, probs: Sequence[float], keep: int) -> None:
        for j, p in enumerate(probs[: len(self.ab)]):
            if j >= keep:
                break
            self.pairs[j].append((_logit(p), 1.0 if j < keep - 1 else 0.0))
            self.n[j] += 1
            if not self.fixed and len(self.pairs[j]) >= TEMP_MIN_N and self.n[j] % TEMP_REFIT == 0:
                xs = [x for x, _ in self.pairs[j]]
                ys = [y for _, y in self.pairs[j]]
                self.ab[j] = fit_logistic(xs, ys, bias=(self.mode == "platt"), a=self.ab[j][0], b=self.ab[j][1])


class SplitCal:
    """Dual rank-deterministic calibrator isolating greedy (T=0) and sampled (T>0) streams."""

    def __init__(self, greedy: FactorCal | TempCal, sampled: FactorCal | TempCal) -> None:
        self.greedy = greedy
        self.sampled = sampled

    def for_regime(self, sampled: bool) -> FactorCal | TempCal:
        return self.sampled if sampled else self.greedy

    def factor(self, j: int, *, sampled: bool = False) -> float:
        return self.for_regime(sampled).factor(j)

    def q(self, j: int, p: float, *, sampled: bool = False) -> float:
        return self.for_regime(sampled).q(j, p)

    def record(self, probs: Sequence[float], keep: int, *, sampled: bool = False) -> None:
        self.for_regime(sampled).record(probs, keep)


def _kept_prefix(drafts: Sequence[int], serial: Sequence[int]) -> int:
    acc = 0
    for d, s in zip(drafts, serial):
        if int(d) != int(s):
            break
        acc += 1
    return acc


def expected_calibration_error(
    xs: Sequence[float], ys: Sequence[float], a: float, b: float = 0.0, bins: int = 10
) -> float:
    """10-bin Expected Calibration Error for sigmoid(a * x + b) against binary outcomes ys."""
    if not xs:
        return 0.0
    buckets = [[0.0, 0.0, 0] for _ in range(bins)]
    for x, y in zip(xs, ys):
        p = _sigmoid(a * x + b)
        bi = min(int(p * bins), bins - 1)
        buckets[bi][0] += p
        buckets[bi][1] += y
        buckets[bi][2] += 1
    return round(sum(abs(sp - sy) for sp, sy, n in buckets if n > 0) / len(xs), 4)


def best_k(qs: Sequence[float], verify: Sequence[float], rate: float, least: int = 0) -> tuple[int, float]:
    """Return optimal draft count k in [least..min(len(qs), len(verify)-1)] maximizing E(k) - rate * verify[k]."""
    es = [1.0]
    run = 1.0
    for q in qs:
        run *= float(q)
        es.append(es[-1] + run)
    top = min(len(qs), len(verify) - 1)
    best_idx, best_surplus = 0, -math.inf
    for k in range(least, top + 1):
        surplus = es[k] - rate * float(verify[k])
        if surplus > best_surplus + 1e-12:
            best_idx, best_surplus = k, surplus
    return best_idx, best_surplus


def fit_regime(passes: Sequence[TracePass], positions: int = 5, *, min_samples: int = 32) -> dict[str, Any]:
    """Fit per-position sequential temperatures and Platt models plus raw and held-out ECE."""
    reached: list[int] = []
    kept: list[int] = []
    cond_accept: list[float | None] = []
    temps: list[float | None] = []
    platt_ab: list[list[float] | None] = []
    ece_raw: list[float | None] = []
    ece_temp: list[float | None] = []
    ece_platt: list[float | None] = []
    heldout_raw: list[float | None] = []
    heldout_temp: list[float | None] = []

    sessions = sorted({p.session for p in passes})
    has_split = len(sessions) >= 2

    for j in range(positions):
        xs, ys = [], []
        tr_x, tr_y, ho_x, ho_y = [], [], [], []
        for p in passes:
            if len(p.serial) > j and len(p.drafts) > j and len(p.conf) > j and _kept_prefix(p.drafts, p.serial) >= j:
                x = _logit(p.conf[j])
                y = 1.0 if int(p.drafts[j]) == int(p.serial[j]) else 0.0
                xs.append(x)
                ys.append(y)
                if has_split:
                    if p.session % 2 == 0:
                        tr_x.append(x)
                        tr_y.append(y)
                    else:
                        ho_x.append(x)
                        ho_y.append(y)
        n = len(xs)
        k_sum = int(sum(ys))
        reached.append(n)
        kept.append(k_sum)
        cond_accept.append(round(k_sum / n, 4) if n else None)
        if n < min_samples:
            temps.append(None)
            platt_ab.append(None)
            ece_raw.append(None)
            ece_temp.append(None)
            ece_platt.append(None)
            heldout_raw.append(None)
            heldout_temp.append(None)
            continue
        a_t, _ = fit_logistic(xs, ys, bias=False, ridge=1.0, steps=20)
        a_p, b_p = fit_logistic(xs, ys, bias=True, ridge=1.0, steps=20)
        temps.append(round(1.0 / a_t, 4))
        platt_ab.append([round(a_p, 4), round(b_p, 4)])
        ece_raw.append(expected_calibration_error(xs, ys, 1.0))
        ece_temp.append(expected_calibration_error(xs, ys, a_t))
        ece_platt.append(expected_calibration_error(xs, ys, a_p, b_p))
        if has_split and len(tr_x) >= max(8, min_samples // 2) and len(ho_x) >= 8:
            a_tr, _ = fit_logistic(tr_x, tr_y, bias=False, ridge=1.0, steps=20)
            heldout_raw.append(expected_calibration_error(ho_x, ho_y, 1.0))
            heldout_temp.append(expected_calibration_error(ho_x, ho_y, a_tr))
        else:
            heldout_raw.append(None)
            heldout_temp.append(None)

    filled: list[float] = []
    last_t = 1.0
    for t in temps:
        if t is not None:
            last_t = t
        filled.append(last_t)

    return {
        "passes": len(passes),
        "reached": reached,
        "kept": kept,
        "conditional_accept": cond_accept,
        "temps": temps,
        "recommended_temps": filled,
        "env_value": ",".join(f"{t:.4f}" for t in filled),
        "platt_ab": platt_ab,
        "ece_raw": ece_raw,
        "ece_temp": ece_temp,
        "ece_platt": ece_platt,
        "heldout_ece_raw": heldout_raw,
        "heldout_ece_temp": heldout_temp,
    }


def _make_one_cal(positions: int, mode: str, temps: Sequence[float] | None) -> FactorCal | TempCal:
    if temps is not None:
        return TempCal(positions, "temp", temps)
    if mode == "factor":
        return FactorCal(positions)
    return TempCal(positions, mode)


def simulate_policy(
    passes: Sequence[TracePass],
    costs: CostTable,
    *,
    split_cal: bool = False,
    mode: str = "factor",
    greedy_temps: Sequence[float] | None = None,
    sampled_temps: Sequence[float] | None = None,
    positions: int = 5,
    skip: bool = True,
) -> dict[str, Any]:
    """Replay passes sequentially through cost-derived depth selection with single-bucket or SplitCal calibration."""
    if not passes:
        return {"rounds": 0, "tokens": 0, "ms": 0.0, "tok_s": 0.0, "tokens_per_round": 0.0, "avg_k": 0.0, "zero_rounds": 0}
    greedy_cal = _make_one_cal(positions, mode, greedy_temps)
    cal: FactorCal | TempCal | SplitCal = (
        SplitCal(greedy_cal, _make_one_cal(positions, mode, sampled_temps if sampled_temps is not None else greedy_temps))
        if (split_cal or sampled_temps is not None)
        else greedy_cal
    )
    rings: dict[int, deque[tuple[float, float]]] = {}
    tot_tokens = 0
    tot_ms = 0.0
    tot_k = 0
    zero_rounds = 0
    rounds = 0
    for p in passes:
        if not p.serial or not p.drafts or not p.conf:
            continue
        sampled = is_sampled(p.noise)
        ring = rings.setdefault(p.slot, deque(maxlen=16))
        rate = (
            sum(t for t, _ in ring) / sum(m for _, m in ring)
            if ring
            else 2.0 / (costs.window_ms(2) + costs.draft)
        )
        top = min(len(p.drafts), len(p.conf), positions)
        if isinstance(cal, SplitCal):
            qs = [cal.q(j, p.conf[j], sampled=sampled) for j in range(top)]
        else:
            qs = [cal.q(j, p.conf[j]) for j in range(top)]
        least = 0 if skip else 1
        k, _ = best_k(qs, costs.verify, rate, least)
        acc = _kept_prefix(p.drafts[:k], p.serial)
        keep = acc + 1
        rows = k + 1
        ms = costs.window_ms(rows) + costs.draft
        if isinstance(cal, SplitCal):
            cal.record(p.conf[:k], keep, sampled=sampled)
            if k == 0:
                cal.record([p.conf[0]], 2 if int(p.serial[0]) == int(p.drafts[0]) else 1, sampled=sampled)
        else:
            cal.record(p.conf[:k], keep)
            if k == 0:
                cal.record([p.conf[0]], 2 if int(p.serial[0]) == int(p.drafts[0]) else 1)
        if k == 0:
            zero_rounds += 1
        ring.append((float(keep), ms))
        tot_tokens += keep
        tot_ms += ms
        tot_k += k
        rounds += 1
    return {
        "rounds": rounds,
        "tokens": tot_tokens,
        "ms": round(tot_ms, 3),
        "tok_s": round(tot_tokens / (tot_ms / 1000.0), 2) if tot_ms > 0.0 else 0.0,
        "tokens_per_round": round(tot_tokens / rounds, 3) if rounds else 0.0,
        "avg_k": round(tot_k / rounds, 3) if rounds else 0.0,
        "zero_rounds": zero_rounds,
    }


def concave_verify_table(base_verify: Sequence[float], target_rows: int = HYBRID_MAX_ROWS) -> list[float]:
    """Extrapolate past measured verify[0..R-1] with piecewise-concave slopes (0.65x 17..32, 0.50x >32)."""
    v = [float(x) for x in base_verify]
    if not v:
        raise ValueError("base_verify must be non-empty")
    need = max(int(target_rows), len(v))
    if need <= len(v):
        return v
    if len(v) >= 2:
        lo_i = max(0, min(7, len(v) - 2))
        hi_i = min(CONCAVE_KNEE_1 - 1, len(v) - 1)
        base_slope = (
            max(0.0, (v[hi_i] - v[lo_i]) / (hi_i - lo_i))
            if hi_i > lo_i
            else max(0.0, v[-1] - v[-2])
        )
    else:
        base_slope = 0.0
    out = list(v)
    while len(out) < need:
        next_row = len(out) + 1
        if next_row <= CONCAVE_KNEE_1:
            slope = base_slope
        elif next_row <= CONCAVE_KNEE_2:
            slope = CONCAVE_HI_SCALE * base_slope
        else:
            slope = CONCAVE_WIDE_SCALE * base_slope
        out.append(out[-1] + slope)
    return out


def ngram_conditional_probs(match_len: int, runner_up_agree: int, copy_len_m: int, count: int) -> list[float]:
    """Cohere Hybrid Spark (arXiv:2611.05611 Eq. 1) per-position conditional acceptance prior."""
    if count <= 0:
        return []
    n_clamped = max(1, min(int(match_len), 15))
    n_term = float(n_clamped - 5)
    a = 1.0 if int(runner_up_agree) else 0.0
    long_match = int(match_len) >= 15
    log_m = math.log(max(15.0, min(float(copy_len_m), float(HYBRID_EXTEND_MAX))) / 15.0) if long_match else 0.0
    hs: list[float] = []
    for pos in range(count):
        beta = _BETA_15[pos] if pos < len(_BETA_15) else _BETA_15[-1]
        if pos == 0:
            logit = beta + _W_FIRST * n_term + _DELTA_AGREE * a
            if long_match:
                logit += _L_FIRST + _KAPPA_FIRST * log_m
        else:
            logit = beta + _W_REST * n_term + _DELTA_AGREE * a
            if long_match:
                logit += _L_REST + _KAPPA_REST * log_m
        hs.append(min(max(_sigmoid(logit), Q_MIN), Q_MAX))
    return hs


def bayes_shrink_probs(hs_prior: Sequence[float], acc: float, tri: float, prior_weight: float) -> list[float]:
    """Blend Eq. (1) logistic prior with online per-band Beta-Binomial (acc, tri) evidence."""
    t = max(0.0, float(tri))
    w = max(1e-6, float(prior_weight))
    if t <= 0.0:
        return [min(max(float(h), Q_MIN), Q_MAX) for h in hs_prior]
    a = max(0.0, min(float(acc), t))
    denom = t + w
    return [min(max((a + w * float(h)) / denom, Q_MIN), Q_MAX) for h in hs_prior]


def price_contains_tail(hs: Sequence[float], d_cap: int, verify: Sequence[float], rate: float) -> int:
    """Return optimal extra copy-tail length t >= 0 maximizing E_tail(t) - rate * delta_ms(t) > 0."""
    d = max(0, int(d_cap))
    tail_hs = hs[d:]
    max_t = min(len(tail_hs), max(0, len(verify) - 1 - d))
    if d <= 0 or max_t <= 0 or rate <= 0.0:
        return 0
    base_ms = float(verify[d])
    best_t, best_v = 0, 0.0
    exp_tail, prod = 0.0, 1.0
    for t in range(1, max_t + 1):
        prod *= min(max(float(tail_hs[t - 1]), 0.0), Q_MAX)
        exp_tail += prod
        delta_ms = max(0.0, float(verify[d + t]) - base_ms)
        val = exp_tail - float(rate) * delta_ms
        if val > best_v + 1e-12:
            best_v = val
            best_t = t
    return best_t


def contains_extend(
    dspark_drafts: Sequence[int], copy_drafts: Sequence[int], *, max_drafts: int = HYBRID_MAX_ROWS - 1
) -> tuple[list[int], bool]:
    """Contains-rule prefix check: graft copy tail onto DSpark prefix when all K tokens agree."""
    d = [int(t) for t in dspark_drafts]
    cap = max(len(d), max(0, int(max_drafts)))
    g = [int(t) for t in copy_drafts][:cap]
    if d and len(g) > len(d) and g[: len(d)] == d:
        return g, True
    return d, False


class HybridSuffixIndex:
    """N-gram suffix index extracting Hybrid Spark features (n, runner_up_agree, copy_len_m) with sentinel isolation."""

    def __init__(self, n: int = 3, *, candidates: int = SUFFIX_CANDIDATES, extend_to: int = HYBRID_EXTEND_MAX) -> None:
        self.n = int(n)
        self.candidates = int(candidates)
        self.extend_to = int(extend_to)
        self.tokens: list[int] = []
        self.ends: dict[tuple[int, ...], list[int]] = {}
        self.indexed = 0

    def extend(self, tokens: Sequence[int]) -> None:
        self.tokens.extend(int(t) for t in tokens)

    def seed_prediction(self, prediction_tokens: Sequence[int]) -> None:
        """Seed OpenAI prediction tokens behind disjoint >= VBASE sentinels so prompt boundaries stay isolated."""
        clean = [int(t) for t in prediction_tokens if int(t) < VBASE]
        if not clean:
            return
        self.tokens.append(PREDICTION_SENTINEL)
        self.tokens.extend(clean)
        self.tokens.append(PREDICTION_SENTINEL)

    def _index(self) -> None:
        last = len(self.tokens)
        end = max(self.indexed, self.n)
        while end < last:
            key = tuple(self.tokens[end - self.n : end])
            self.ends.setdefault(key, []).append(end)
            end += 1
        self.indexed = max(self.indexed, last)

    def match_with_features(self) -> tuple[int, int, int, int]:
        """Return (match_len, best_end, runner_up_agree, copy_len_m)."""
        t = self.tokens
        length_total = len(t)
        if length_total <= self.n:
            return 0, -1, 0, 0
        self._index()
        ends = self.ends.get(tuple(t[length_total - self.n :]))
        if not ends:
            return 0, -1, 0, 0
        ext = self.extend_to
        best_len, best_end = 0, -1
        runner_len, runner_end = 0, -1
        for end in reversed(ends[-self.candidates :]):
            length = self.n
            limit = min(ext, end)
            while length < limit and t[end - 1 - length] == t[length_total - 1 - length]:
                length += 1
            if length > best_len:
                runner_len, runner_end = best_len, best_end
                best_len, best_end = length, end
            elif length > runner_len:
                runner_len, runner_end = length, end
            if best_len >= ext and runner_len >= ext:
                break
        if best_end < 0:
            return 0, -1, 0, 0
        if runner_end < 0:
            agree = 1
        else:
            best_next = t[best_end] if best_end < length_total else -1
            runner_next = t[runner_end] if runner_end < length_total else -1
            agree = 1 if best_next == runner_next else 0
        return best_len, best_end, agree, min(best_len, HYBRID_EXTEND_MAX)

    def propose_with_features(self, count: int, min_match: int = 1) -> tuple[list[int], int, int, int]:
        """Return (drafts, match_len, runner_up_agree, copy_len_m), halting cleanly at >= VBASE sentinels."""
        length, end, agree, copy_m = self.match_with_features()
        if end < 0 or length < min_match or count <= 0:
            return [], length, agree, copy_m
        t = self.tokens
        out: list[int] = []
        for i in range(count):
            j = end + i
            d = t[j] if j < len(t) else out[j - len(t)]
            if d >= VBASE:
                break
            out.append(d)
        return out, length, agree, copy_m


def _load_costs(path: Path | None) -> CostTable:
    if path is None:
        return CostTable(verify=DEFAULT_GB10_VERIFY_MS, draft=DEFAULT_GB10_DRAFT_MS)
    doc = json.loads(path.read_text(encoding="utf-8"))
    return CostTable(verify=tuple(float(x) for x in doc["verify"]), draft=float(doc["draft"]))


def analyze_trace(
    passes: Sequence[TracePass], costs: CostTable, *, positions: int = 5, min_samples: int = 32
) -> dict[str, Any]:
    """Fit greedy/sampled/native-T=1.0 regimes and replay single-bucket vs SplitCal policies."""
    greedy = [p for p in passes if not is_sampled(p.noise)]
    sampled = [p for p in passes if is_sampled(p.noise)]
    native_t1 = [p for p in sampled if is_native_t1(p.noise)]
    fit_all = fit_regime(passes, positions, min_samples=min_samples)
    fit_greedy = fit_regime(greedy, positions, min_samples=min_samples)
    fit_sampled = fit_regime(sampled, positions, min_samples=min_samples)
    fit_t1 = fit_regime(native_t1, positions, min_samples=min_samples)
    sims = {
        "single_factor": simulate_policy(passes, costs, split_cal=False, mode="factor", positions=positions),
        "split_factor": simulate_policy(passes, costs, split_cal=True, mode="factor", positions=positions),
        "split_temp_online": simulate_policy(passes, costs, split_cal=True, mode="temp", positions=positions),
        "split_temp_fitted": simulate_policy(
            passes,
            costs,
            split_cal=True,
            mode="temp",
            greedy_temps=fit_greedy["recommended_temps"],
            sampled_temps=fit_sampled["recommended_temps"],
            positions=positions,
        ),
    }
    return {
        "counts": {
            "total": len(passes),
            "greedy": len(greedy),
            "sampled": len(sampled),
            "native_t1": len(native_t1),
        },
        "fits": {
            "all": fit_all,
            "greedy": fit_greedy,
            "sampled": fit_sampled,
            "native_t1": fit_t1,
        },
        "simulations": sims,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Path to JSONL DSpark pass trace")
    parser.add_argument(
        "--costs",
        type=Path,
        default=None,
        help="Optional calibration JSON with verify[] and draft (defaults to external TP=3 GB10 fallback table)",
    )
    parser.add_argument("--positions", type=int, default=5, help="DSpark draft positions (default: 5)")
    parser.add_argument("--min-samples", type=int, default=32, help="Minimum samples per position to fit (default: 32)")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output file path")
    args = parser.parse_args(argv)
    passes = load_passes(args.trace)
    costs = _load_costs(args.costs)
    report = analyze_trace(passes, costs, positions=args.positions, min_samples=args.min_samples)
    encoded = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
