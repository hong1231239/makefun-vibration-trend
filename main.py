"""Vibration trend classification and onset estimation.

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
  3. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, is insufficient_data.
  4. Rule C: 2-5 elevated readings at the very end, with under 7 days from
     the midpoint between the last pre-departure reading and the first
     elevated tail reading, is insufficient_data.
  5. Levels are the histogram mode (0.1 dex bins) of the raw values over
     the first half / last quarter: the mode is the dominant persistent
     level, so restart transients and the lower operating level do not
     move it.  Noise comes from a long-window rolling median (averages
     out cycles and multi-day operating blocks); a long-window rolling
     75th percentile finds peaks.  A peak that recovers is a spike; a
     lasting elevation that keeps rising is a sustained rise; a lasting
     elevation that plateaus is a step; anything else is no change.
     Onset is the first raw reading that clears a noise-aware margin
     with the median of the readings in the next 7 days confirming it
     (a transient followed by a gap cannot confirm).
"""

import json
import math
import os

# --- tunables (dex = log10 units) -------------------------------------------
FLOOR_DEX = 0.8          # active if within this of the 75th pct of log values
REINCLUDE_RATIO = 2.5    # re-include a below-threshold block joining gradually
GLITCH_DEX = 0.5         # both-sides outlier distance for a glitch
GLITCH_NEIGH = 3         # neighbours each side for the glitch medians
LONG_WIN = 15            # long rolling window (readings) for baseline curves
MODE_BIN_DEX = 0.20      # histogram bin width for the level mode
CHANGE_MIN_DEX = 0.07    # smallest end elevation counted as a change
SPIKE_ELEV_DEX = 0.15    # elevation defining the spike region
SPIKE_PEAK_DEX = 0.22    # peak above baseline for a spike
SPIKE_MIN_READINGS = 5   # spike region must hold at least this many readings
SPIKE_MIN_DAYS = 2.0     # ... spanning at least this long
SPIKE_RECOVERY_DEX = 0.25  # end may sit at most this above baseline (spike)
SPIKE_PEAK_ABOVE_END = 0.12  # peak must exceed the end level by this (recovery)
ONSET_MIN_DEX = 0.06     # smallest onset-threshold elevation
ONSET_CONFIRM_DAYS = 7.0  # onset confirmation window (days)
RISE_RATIO = 1.3         # end level / quarter-post-onset level for a rise
RISE_SLOPE_DEX_DAY = 0.008  # end slope for a rise
RULE_C_ELEV_DEX = 0.15   # tail elevation for rule C
RULE_C_MAX_DAYS = 7.0    # tail midpoint-to-end limit for rule C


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

    # ---- 3. glitches (both-sides outliers among active readings) ---------
    La = [L[i] for i in act_idx]
    m_act = len(act_idx)
    glitch = [False] * m_act
    for k in range(m_act):
        prev = La[max(0, k - GLITCH_NEIGH):k]
        nxt = La[k + 1:k + 1 + GLITCH_NEIGH]
        if prev and nxt:
            pm = med(prev)
            nm = med(nxt)
            if (La[k] - pm > GLITCH_DEX and La[k] - nm > GLITCH_DEX) or \
               (pm - La[k] > GLITCH_DEX and nm - La[k] > GLITCH_DEX):
                glitch[k] = True

    clean_idx = [act_idx[k] for k in range(m_act) if not glitch[k]]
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
        the readings in the next 7 days (at least 3 of them)."""
        for k in range(m):
            if Lc[k] > thr_onset:
                nxt = [Lc[j] for j in range(k + 1, m)
                       if tc[j] <= tc[k] + ONSET_CONFIRM_DAYS]
                if len(nxt) >= 3 and med(nxt) > thr_onset:
                    return tc[k]
                if len(nxt) < 3 and k + 1 >= m:
                    return tc[k]
        return None

    # ---- 6. spike: a sustained peak that recovers --------------------------
    best_run = (0, -1, -1)  # (length, start, end) in indices
    k = 0
    while k < m:
        if s_hi[k] > b0 + SPIKE_ELEV_DEX:
            j = k
            while j < m and s_hi[j] > b0 + SPIKE_ELEV_DEX:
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
        onset = onset_by_crossing()
        if onset is None:
            onset = tc[0]
        # Rise vs step: does the level keep climbing well after onset?
        post_span = tc[-1] - onset
        if post_span > 0:
            q_lo = onset + 0.20 * post_span
            q_hi = onset + 0.40 * post_span
            q_vals = [s_hi[k] for k in range(m) if q_lo <= tc[k] <= q_hi]
            bq = med(q_vals) if q_vals else b0
            ratio = 10.0 ** (bend - bq)
            # End slope over the last 30% of the post-onset span.
            e_lo = onset + 0.70 * post_span
            e_idx = [k for k in range(m) if tc[k] >= e_lo]
            slope = 0.0
            if len(e_idx) >= 3:
                xs = [tc[k] for k in e_idx]
                ys = [s_hi[k] for k in e_idx]
                xm = sum(xs) / len(xs)
                ym = sum(ys) / len(ys)
                den = sum((x - xm) ** 2 for x in xs)
                if den > 0:
                    slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den
            if ratio > RISE_RATIO or slope > RISE_SLOPE_DEX_DAY:
                return "sustained_rise", onset
            return "step_stable", onset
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
