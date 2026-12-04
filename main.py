"""Vibration trend classification and onset estimation — v2.

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file in
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).  Python 3.13, standard library only.

Method (all in log10 amplitude space, where ratios become differences):
  1. Floor/inactive readings sit far below the active level.  A reading is
     active when it lies within 0.8 dex of the 75th percentile of all log
     values.  A below-threshold block that joins the next active reading
     gradually (ratio < 2.5x) is re-included: the early part of a large
     rise, not a floor.
  2. Isolated glitches (a reading far from the medians on BOTH sides) are
     removed from the value analysis but kept for the active count/span.
     v2: a point that recurs at the same level elsewhere in the series
     (a recurring operating level, not a one-off) is kept — the global
     support count decides.
  3. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, is insufficient_data.
  4. Rule C: 2-5 elevated readings at the very end, with under 7 days from
     the midpoint between the last pre-departure reading and the first
     elevated tail reading, is insufficient_data.
  5. Levels are the bimodal-gap estimate of the raw values over the first
     half / last quarter.  Noise comes from a long-window rolling median;
     a long-window rolling 75th percentile finds peaks.  A peak that
     recovers is a spike; a lasting elevation that keeps rising is a
     sustained rise; a lasting elevation that plateaus is a step; anything
     else is no change.  v2: an O(N) prefix-sum hinge/step fit (continuous
     hinge y = b0 + beta*max(0, t-t0) vs two-level step) sharpens the
     rise/step call and the onset: a clean linear rise takes the hinge
     t0 (fixing the slow-rise threshold lag), a step takes the step t0
     with a conditional ramp backtrack, and anything curved falls back
     to the threshold crossing.  Spike runs break at time gaps so a gap
     inside a spike cannot stretch the run.
     Onset is otherwise the first raw reading that clears a noise-aware
     margin with the median of the readings in the next 7 days
     confirming it (a transient followed by a gap cannot confirm).
"""

import bisect
import json
import math
import os

# --- tunables (dex = log10 units) -------------------------------------------
FLOOR_DEX = 0.8          # active if within this of the 75th pct of log values
REINCLUDE_RATIO = 2.5    # re-include a below-threshold block joining gradually
GLITCH_DEX = 0.5         # both-sides outlier distance for a glitch
GLITCH_NEIGH = 3         # neighbours each side for the glitch medians
GLITCH_SUPPORT_DEX = 0.15  # half-width of the global-support window (dex)
GLITCH_SUPPORT_DOWN_MIN = 3    # min support to keep a recurring LOW level
GLITCH_SUPPORT_DOWN_FRAC = 0.015
GLITCH_SUPPORT_UP_MIN = 5      # min support to keep a recurring HIGH level
GLITCH_SUPPORT_UP_FRAC = 0.05
LONG_WIN = 15            # long rolling window (readings) for baseline curves
MODE_BIN_DEX = 0.20      # histogram bin width for the level mode
CHANGE_MIN_DEX = 0.07    # smallest end elevation counted as a change
SPIKE_ELEV_DEX = 0.15    # elevation defining the spike region
SPIKE_PEAK_DEX = 0.22    # peak above baseline for a spike
SPIKE_MIN_READINGS = 5   # spike region must hold at least this many readings
SPIKE_MIN_DAYS = 2.0     # ... spanning at least this long
SPIKE_RECOVERY_DEX = 0.25  # end may sit at most this above baseline (spike)
SPIKE_PEAK_ABOVE_END = 0.12  # peak must exceed the end level by this (recovery)
SPIKE_GAP_DAYS = 8.0     # break a spike run at a time gap this wide or wider
ONSET_MIN_DEX = 0.06     # smallest onset-threshold elevation
ONSET_CONFIRM_DAYS = 7.0  # onset confirmation window (days)
RISE_RATIO = 1.3         # end level / quarter-post-onset level for a rise
RISE_SLOPE_DEX_DAY = 0.008  # end slope for a rise
RULE_C_ELEV_DEX = 0.15   # tail elevation for rule C
RULE_C_MAX_DAYS = 7.0    # tail midpoint-to-end limit for rule C
# --- v2 fit tunables ---------------------------------------------------------
FIT_RISE_RATIO = 0.6     # SSE_hinge/SSE_step below this: a rise, not a step
FIT_STEP_RATIO = 1.5     # SSE_hinge/SSE_step above this: a step, not a rise
HINGE_SLOPE_LO = 0.8     # post-hinge slope ratio gate for trusting hinge t0
HINGE_SLOPE_HI = 1.25
HINGE_MAX_EARLY_DAYS = 12.0  # hinge t0 may not precede the crossing by more
STEP_RAMP_DAYS = 15.0    # max backtrack when locating a step's ramp start
STEP_RAMP_FRAC = 0.25    # ramp evidence: pre-t0 level this far up the step
STEP_RAMP_STOP_FRAC = 0.10  # backtrack stops when the level falls to this


def med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def quant(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    i = q * (len(s) - 1)
    lo = int(math.floor(i))
    hi = min(lo + 1, len(s) - 1)
    f = i - lo
    return s[lo] * (1.0 - f) + s[hi] * f


def iqr_sigma(xs):
    """Robust noise scale from the interquartile range (log space)."""
    if len(xs) < 4:
        return 0.05
    iqr = quant(xs, 0.75) - quant(xs, 0.25)
    return max(0.005, iqr / 1.349)


def rolling_q(xs, win, q):
    n = len(xs)
    half = win // 2
    out = []
    for k in range(n):
        lo = max(0, k - half)
        hi = min(n, k + half + 1)
        out.append(quant(xs[lo:hi], q))
    return out


def level_estimate(xs, ts):
    """Level of a window that may contain two operating levels.

    Finds the largest log-gap separating two substantial clusters. If the
    clusters are interleaved in time (recurring operating levels) the
    upper level is the baseline; if they are separated in time (a step
    inside the window) the earlier cluster is the pre-change level.
    Falls back to the median when there is no bimodal split.
    """
    if not xs:
        return 0.0
    pairs = sorted(zip(xs, ts))
    s = [p[0] for p in pairs]
    n = len(s)
    best_gap = 0.0
    best_i = -1
    for i in range(n - 1):
        g = s[i + 1] - s[i]
        if g > best_gap:
            best_gap = g
            best_i = i
    if best_gap >= 0.3 and best_i >= 0:
        lo_n = best_i + 1
        hi_n = n - lo_n
        if lo_n >= 0.2 * n and hi_n >= 0.2 * n:
            lo_times = [p[1] for p in pairs[:best_i + 1]]
            hi_times = [p[1] for p in pairs[best_i + 1:]]
            span_t = (max(ts) - min(ts)) if ts else 0.0
            # Range overlap: operating levels recur throughout the window,
            # while a step's two levels occupy disjoint time ranges.
            overlap = min(max(lo_times), max(hi_times)) - \
                max(min(lo_times), min(hi_times))
            if overlap > 0.25 * span_t:
                return med(s[best_i + 1:])      # operating levels: upper
            lo_t = med(lo_times)
            hi_t = med(hi_times)
            return med(s[:best_i + 1]) if lo_t < hi_t else med(s[best_i + 1:])
    return med(s)


def mode_level(xs):
    """Dominant persistent level: median of the readings in the fullest
    0.1-dex histogram bin (ties break toward the higher bin)."""
    if not xs:
        return 0.0
    bins = {}
    for x in xs:
        b = int(math.floor(x / MODE_BIN_DEX))
        bins.setdefault(b, []).append(x)
    best = None
    for b in sorted(bins):
        if best is None or len(bins[b]) > len(bins[best]) or \
           (len(bins[b]) == len(bins[best]) and b > best):
            best = b
    return med(bins[best])


def detect_glitches(logs):
    """Both-sides outliers, with a global-support rescue for recurring
    operating levels.

    A reading is a glitch candidate when it sits more than GLITCH_DEX
    above (or below) the medians of its neighbours on BOTH sides.  A
    candidate is kept, not removed, when enough other active readings
    sit within GLITCH_SUPPORT_DEX of its value: a lone low reading
    between high ones is a glitch, but a low level the series keeps
    returning to is a real operating level.  Returns a boolean list.
    """
    m = len(logs)
    glitch = [False] * m
    if m < 7:
        return glitch
    ordered = sorted(logs)
    down_min = max(GLITCH_SUPPORT_DOWN_MIN, int(m * GLITCH_SUPPORT_DOWN_FRAC))
    up_min = max(GLITCH_SUPPORT_UP_MIN, int(m * GLITCH_SUPPORT_UP_FRAC))
    for k in range(m):
        prev = logs[max(0, k - GLITCH_NEIGH):k]
        nxt = logs[k + 1:k + 1 + GLITCH_NEIGH]
        if not prev or not nxt:
            continue
        pm = med(prev)
        nm = med(nxt)
        up = logs[k] - pm > GLITCH_DEX and logs[k] - nm > GLITCH_DEX
        down = pm - logs[k] > GLITCH_DEX and nm - logs[k] > GLITCH_DEX
        if not (up or down):
            continue
        # Global support: how many active readings share this level?
        lo_i = bisect.bisect_left(ordered, logs[k] - GLITCH_SUPPORT_DEX)
        hi_i = bisect.bisect_right(ordered, logs[k] + GLITCH_SUPPORT_DEX)
        support = hi_i - lo_i
        if down and support >= down_min:
            continue
        if up and support >= up_min:
            continue
        glitch[k] = True
    return glitch


def fit_trend_models(ts, ys, min_pre_pts=6, min_pre_span=10.0,
                     min_post_pts=7, min_post_span=14.0):
    """O(N) prefix-sum fits of a continuous hinge and a two-level step.

    Hinge: y(t) = b0 + beta * max(0, t - t0), beta > 0.
    Step:  y(t) = b0 (t < t0), b1 (t >= t0), b1 > b0.
    Cut points must satisfy Rule 4 (at least min_pre_pts / min_pre_span
    before the onset, at least min_post_pts / min_post_span after it).
    Returns {"hinge": (sse, k, t0, b0, beta) | None,
             "step": (sse, k, t0, b0, b1) | None,
             "flat_sse": float}.
    """
    n = len(ts)
    if n < min_pre_pts + min_post_pts:
        return {"hinge": None, "step": None, "flat_sse": 0.0}
    p_y = [0.0] * (n + 1)
    p_y2 = [0.0] * (n + 1)
    p_t = [0.0] * (n + 1)
    p_t2 = [0.0] * (n + 1)
    p_ty = [0.0] * (n + 1)
    for i in range(n):
        t = ts[i]
        y = ys[i]
        p_y[i + 1] = p_y[i] + y
        p_y2[i + 1] = p_y2[i] + y * y
        p_t[i + 1] = p_t[i] + t
        p_t2[i + 1] = p_t2[i] + t * t
        p_ty[i + 1] = p_ty[i] + t * y
    total_y = p_y[n]
    total_y2 = p_y2[n]
    t_first = ts[0]
    t_last = ts[-1]
    best_hinge = None
    best_step = None
    for k in range(min_pre_pts, n - min_post_pts + 1):
        t0 = ts[k]
        if ts[k - 1] - t_first < min_pre_span:
            continue
        if t_last - t0 < min_post_span:
            break
        # Step model, closed form from the two segment means.
        n1 = k
        n2 = n - k
        sy1 = p_y[k]
        sy2 = total_y - sy1
        b0_s = sy1 / n1
        b1_s = sy2 / n2
        if b1_s > b0_s:
            sse_s = total_y2 - (sy1 * sy1) / n1 - (sy2 * sy2) / n2
            if best_step is None or sse_s < best_step[0]:
                best_step = (sse_s, k, t0, b0_s, b1_s)
        # Hinge model, closed form from prefix sums of the post segment.
        # u = max(0, t - t0); regress y on (1, u) over the whole series.
        st2 = p_t[n] - p_t[k]
        st2_sq = p_t2[n] - p_t2[k]
        sty2 = p_ty[n] - p_ty[k]
        sum_u = st2 - n2 * t0
        sum_u2 = st2_sq - 2.0 * t0 * st2 + n2 * t0 * t0
        sum_uy = sty2 - t0 * sy2
        det = n * sum_u2 - sum_u * sum_u
        if det > 1e-12:
            beta = (n * sum_uy - sum_u * total_y) / det
            if beta > 0.0:
                b0_h = (total_y - sum_u * beta) / n
                sse_h = total_y2 - b0_h * total_y - beta * sum_uy
                if best_hinge is None or sse_h < best_hinge[0]:
                    best_hinge = (sse_h, k, t0, b0_h, beta)
    return {
        "hinge": best_hinge,
        "step": best_step,
        "flat_sse": total_y2 - (total_y * total_y) / n,
    }


def _seg_slope(ts, ys):
    """Least-squares slope of (ts, ys); 0.0 when degenerate."""
    n = len(ts)
    if n < 2:
        return 0.0
    xm = sum(ts) / n
    ym = sum(ys) / n
    den = sum((x - xm) ** 2 for x in ts)
    if den <= 0:
        return 0.0
    return sum((x - xm) * (y - ym) for x, y in zip(ts, ys)) / den


def hinge_onset_is_linear(ts, ys, hinge):
    """Is the hinge a trustworthy onset model for this series?

    A single straight hinge only pins the onset when the rise really
    is one straight climb: the slope in the first half of the post
    segment and in the second half must agree.  Curved rises
    (accelerating or saturating) bias the hinge onset early or late,
    so they fall back to the threshold crossing.
    """
    if hinge is None:
        return False
    _sse, k, t0, _b0, _beta = hinge
    post_t = [x for x in ts if x >= t0]
    post_y = [y for x, y in zip(ts, ys) if x >= t0]
    if len(post_t) < 8:
        return False
    h = len(post_t) // 2
    s1 = _seg_slope(post_t[:h], post_y[:h])
    s2 = _seg_slope(post_t[h:], post_y[h:])
    if s1 <= 0 or s2 <= 0:
        return False
    ratio = s2 / s1
    return HINGE_SLOPE_LO <= ratio <= HINGE_SLOPE_HI


def step_ramp_start(ts, ys, step):
    """Onset for a step: the step model's t0, backtracked only when the
    data shows a real ramp into it.

    An abrupt step keeps t0.  A finite-slope ramp shows up as readings
    already well up the step in the days before t0; then walk back to
    where the climb started (at most STEP_RAMP_DAYS).
    """
    _sse, k, t0, b0, b1 = step
    span = b1 - b0
    if span <= 0:
        return t0
    # Evidence of a ramp: the median of the readings just before t0 is
    # already a good way up the step.
    before = [(x, y) for x, y in zip(ts, ys)
              if t0 - STEP_RAMP_DAYS <= x < t0]
    if len(before) < 3:
        return t0
    recent = [y for x, y in before if x >= t0 - 5.0]
    if not recent:
        return t0
    if med(recent) < b0 + STEP_RAMP_FRAC * span:
        return t0
    # Walk back from t0 while the level stays clearly above baseline.
    stop_level = b0 + STEP_RAMP_STOP_FRAC * span
    onset = t0
    for x, y in reversed(before):
        if y <= stop_level:
            break
        onset = x
        if t0 - onset >= STEP_RAMP_DAYS:
            break
    return onset


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    L = [math.log10(x) for x in v]

    # ---- 1. floor / active -------------------------------------------------
    q75 = quant(L, 0.75)
    thr = q75 - FLOOR_DEX
    cand_floor = [x < thr for x in L]
    active = [not c for c in cand_floor]
    # Re-include a below-threshold block that joins the next active reading
    # gradually (a large rise's early part, not a floor).
    i = 0
    while i < n:
        if cand_floor[i]:
            j = i
            while j < n and cand_floor[j]:
                j += 1
            if j < n and (L[j] - L[j - 1]) < math.log10(REINCLUDE_RATIO):
                for k in range(i, j):
                    active[k] = True
            i = j
        else:
            i += 1

    act_idx = [i for i in range(n) if active[i]]
    n_act = len(act_idx)
    t_act = [t[i] for i in act_idx]

    # ---- 2. rules A / B ----------------------------------------------------
    if n_act < 15:
        return "insufficient_data", None
    if t_act[-1] - t_act[0] < 14.0:
        return "insufficient_data", None

    # ---- 3. glitches (v2: both-sides outliers, recurring levels kept) ----
    La = [L[i] for i in act_idx]
    glitch = detect_glitches(La)

    clean_idx = [act_idx[k] for k in range(len(act_idx)) if not glitch[k]]
    if len(clean_idx) < 10:
        return "insufficient_data", None
    tc = [t[i] for i in clean_idx]
    Lc = [L[i] for i in clean_idx]
    m = len(tc)
    span = tc[-1] - tc[0]

    # ---- 4. rule C: short elevated tail at the very end --------------------
    bulk = Lc[:-6] if m > 12 else Lc[:max(1, m // 2)]
    b0c = med(bulk)
    k = 0
    while k < m and Lc[m - 1 - k] > b0c + RULE_C_ELEV_DEX:
        k += 1
    if 2 <= k <= 5:
        t_first_tail = tc[m - k]
        # last pre-departure ACTIVE timestamp (glitches kept for the times)
        t_pre = None
        for tt in reversed(t_act):
            if tt < t_first_tail:
                t_pre = tt
                break
        if t_pre is not None:
            midpoint = 0.5 * (t_pre + t_first_tail)
            # a decaying tail is a restart transient, not a departure
            decaying = (Lc[m - 1] < Lc[m - k] - 0.10) and \
                all(Lc[m - 1 - j] <= Lc[m - k] + 0.05 for j in range(k))
            if (t_act[-1] - midpoint) < RULE_C_MAX_DAYS and not decaying:
                return "insufficient_data", None

    # ---- 5. levels, noise, baseline curves ---------------------------------
    half = max(1, m // 2)
    quarter = max(1, m // 4)
    b0 = level_estimate(Lc[:half], tc[:half])
    bend = level_estimate(Lc[-quarter:], tc[-quarter:])
    # Long-window curves: median (noise) and 75th pct (peaks).
    s_med = rolling_q(Lc, LONG_WIN, 0.50)
    s_hi = rolling_q(Lc, LONG_WIN, 0.75)
    t0_span = tc[0] + 0.20 * span
    early_med = [s_med[k] for k in range(m) if tc[k] <= t0_span]
    sig = iqr_sigma(early_med)
    bpeak = max(s_hi)
    thr_change = max(CHANGE_MIN_DEX, 3.0 * sig)
    thr_onset = b0 + max(ONSET_MIN_DEX, 1.5 * sig)

    def onset_by_crossing():
        """First raw reading clearing thr_onset, confirmed by the median of
        the readings in the next 7 days (at least 3 of them).  The
        confirmation sample is capped at 30 readings: with dense sampling
        a 7-day window can hold hundreds, and the median of the first 30
        confirms just as well while keeping the scan O(1) per candidate.
        (Dev series hold ~7 readings per window, so this never triggers
        there and their outputs are unchanged.)"""
        for k in range(m):
            if Lc[k] > thr_onset:
                nxt = []
                for j in range(k + 1, m):
                    if tc[j] > tc[k] + ONSET_CONFIRM_DAYS:
                        break
                    nxt.append(Lc[j])
                    if len(nxt) >= 30:
                        break
                if len(nxt) >= 3 and med(nxt) > thr_onset:
                    return tc[k]
                if len(nxt) < 3 and k + 1 >= m:
                    return tc[k]
        return None

    # ---- 6. spike: a sustained peak that recovers --------------------------
    # v2: a wide time gap breaks a run, so a gap inside a spike cannot
    # stretch the run or drag the onset.
    best_run = (0, -1, -1)  # (length, start, end) in indices
    k = 0
    while k < m:
        if s_hi[k] > b0 + SPIKE_ELEV_DEX:
            j = k
            while j < m and s_hi[j] > b0 + SPIKE_ELEV_DEX:
                if j > k and tc[j] - tc[j - 1] > SPIKE_GAP_DAYS:
                    break
                j += 1
            if j - k > best_run[0]:
                best_run = (j - k, k, j - 1)
            k = j
        else:
            k += 1
    run_len, run_s, run_e = best_run
    if run_len >= SPIKE_MIN_READINGS and run_len > 0:
        run_days = tc[run_e] - tc[run_s]
        peak_in_run = max(s_hi[run_s:run_e + 1])
        # A spike must show recovery: the run must end well before the
        # series ends, so post-peak readings exist to confirm the return.
        recovered = (tc[-1] - tc[run_e]) >= SPIKE_MIN_DAYS
        if run_days >= SPIKE_MIN_DAYS and \
           peak_in_run > b0 + SPIKE_PEAK_DEX and \
           (bpeak - bend) > SPIKE_PEAK_ABOVE_END and \
           (bend - b0) < SPIKE_RECOVERY_DEX and recovered:
            onset = onset_by_crossing()
            if onset is None or onset > tc[run_e]:
                onset = tc[run_s]
            return "spike_recovery", onset

    # ---- 7. lasting change: rise or step -----------------------------------
    if (bend - b0) > thr_change:
        # v2: O(N) hinge/step fit on the clean series, for the rise/step
        # call and for a sharper onset.
        fit = fit_trend_models(tc, Lc)
        hinge = fit["hinge"]
        step = fit["step"]
        fit_ratio = None
        if hinge is not None and step is not None and step[0] > 0:
            fit_ratio = hinge[0] / step[0]

        onset = onset_by_crossing()
        if onset is None:
            onset = tc[0]

        # Rise vs step: the fit ratio is decisive at the extremes; in
        # between, keep v1's end-level ratio / end-slope call.
        is_rise = None
        if fit_ratio is not None:
            if fit_ratio < FIT_RISE_RATIO:
                is_rise = True
            elif fit_ratio > FIT_STEP_RATIO:
                is_rise = False
        if is_rise is None:
            post_span = tc[-1] - onset
            if post_span > 0:
                q_lo = onset + 0.20 * post_span
                q_hi = onset + 0.40 * post_span
                q_vals = [s_hi[k] for k in range(m) if q_lo <= tc[k] <= q_hi]
                bq = med(q_vals) if q_vals else b0
                ratio = 10.0 ** (bend - bq)
                e_lo = onset + 0.70 * post_span
                e_idx = [k for k in range(m) if tc[k] >= e_lo]
                slope = 0.0
                if len(e_idx) >= 3:
                    slope = _seg_slope([tc[k] for k in e_idx],
                                       [s_hi[k] for k in e_idx])
                is_rise = ratio > RISE_RATIO or slope > RISE_SLOPE_DEX_DAY
            else:
                is_rise = False

        if is_rise:
            # A clean linear rise takes the hinge t0 (fixes the slow-rise
            # threshold lag); curved rises keep the threshold crossing.
            if hinge is not None and hinge_onset_is_linear(tc, Lc, hinge):
                t_hinge = hinge[2]
                if t_hinge <= onset and onset - t_hinge <= HINGE_MAX_EARLY_DAYS:
                    onset = t_hinge
            return "sustained_rise", onset
        # Step: the step model's t0, backtracked only on ramp evidence.
        if step is not None:
            onset = step_ramp_start(tc, Lc, step)
        return "step_stable", onset

    # ---- 8. no change -------------------------------------------------------
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        t = data["timestamps"]
        v = data["values"]
        label, onset = classify(t, v)
        if onset is not None:
            onset = min(max(onset, t[0]), t[-1])
            onset = round(onset, 4)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
