"""Vibration trend classification and onset estimation.

Reads one case from MAKEFUN_INPUT_DIR/<id>.in (a JSON line with
"timestamps" and "values") and writes {"label", "onset_time"} to
MAKEFUN_OUTPUT_DIR/<id>.out.

Method (log space, robust throughout):
  1. Separate inactive "floor" readings (long low runs far below the
     series' high level, or below an absolute floor band) from active
     readings. Isolated extreme readings are glitches: they still count
     as active readings for the data rules, but never drive a level.
  2. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, is insufficient_data whatever the shape.
  3. Window the active readings by count (~8 per window) and level each
     window by its upper operating cluster (gap split) or its median.
     A departure is the first window whose level leaves the early
     baseline and stays away (step / sustained rise), or one elevated
     window followed by a return toward baseline (spike).
  4. Onset: for a sharp transition, the midpoint between the last
     baseline reading and the first persistently elevated reading; for
     a sustained rise, a piecewise fit (flat, then linear in log or in
     value, whichever fits better) over the window levels.
  5. A departure is only a confirmed change when at least 6 active
     readings strictly before onset span at least 10 days and at least
     7 at/after onset span at least 14 days; otherwise a tail-only
     departure of 2-5 elevated readings inside 7 days is rule C
     (insufficient_data), and anything else with no confirmed change
     is no_change.
"""

import json
import math
import os
import sys
from statistics import median

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def _quantile(sorted_vals, p):
    """Quantile of an already sorted list (linear interpolation)."""
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    if n == 1:
        return sorted_vals[0]
    pos = (n - 1) * p
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def classify(t, v):
    n = len(t)
    if n < 15:
        return "insufficient_data", None
    y = [math.log(x) for x in v]

    # ---- active / floor separation -------------------------------------
    # A reading is "low" when it sits in the generator's inactive band
    # (near 0.02-0.2 absolute, whatever the baseline) and far below the
    # series' high level. The high level is the 85th percentile: when
    # floor readings are the majority, a lower quantile collapses to
    # the floor itself. The absolute band is what keeps a low baseline
    # or a pre-step level from being called floor. A low reading is
    # floor only as part of a run of at least 4, or spanning at least
    # 5 days: recurring low operating levels come in short runs and
    # are active readings.
    vsorted = sorted(v)
    high = _quantile(vsorted, 0.85)
    low = [(vv < 0.22 and vv < high / 2.5) for vv in v]
    floor = [False] * n
    i = 0
    while i < n:
        if not low[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and low[j + 1]:
            j += 1
        if j - i + 1 >= 4 or t[j] - t[i] >= 5.0:
            for q in range(i, j + 1):
                floor[q] = True
        i = j + 1
    # A floor run whose level sits close to the surrounding active trend
    # is a real low baseline, not an inactive period: restore it.
    act = [not f for f in floor]
    _restore_low_baseline(t, y, act, floor)

    act_idx = [i for i in range(n) if act[i]]
    n_act = len(act_idx)
    if n_act < 15:
        return "insufficient_data", None
    t0 = t[act_idx[0]]
    t1 = t[act_idx[-1]]
    span = t1 - t0
    if span < 14.0:
        return "insufficient_data", None

    # ---- window levels ---------------------------------------------------
    # Count-based windows (~8 active readings each): with recurring
    # operating levels, a time window can hold mostly one level and its
    # quantile then lands on the wrong cluster. A window of several
    # readings from both levels lets the level be the upper cluster's
    # median (gap split), or the plain median when unimodal.
    size = n_act // 10
    if size < 6:
        size = 6
    elif size > 12:
        size = 12
    centers = []
    levels = []
    starts = []
    win_groups = []
    # count-based windows; a trailing window with fewer than 3
    # readings (the dense tail cluster split off) has an unreliable
    # level, so fold it into the previous window
    groups = [act_idx[w0:w0 + size] for w0 in range(0, n_act, size)]
    if len(groups) >= 2 and len(groups[-1]) < 3:
        groups[-2].extend(groups[-1])
        groups.pop()
    for grp in groups:
        ys = sorted(y[i] for i in grp)
        centers.append(median([t[i] for i in grp]))
        starts.append(t[grp[0]])
        levels.append(_window_level(ys))
        win_groups.append(grp)
    m = len(levels)
    if m < 3:
        return "no_change", None

    # ---- early baseline ---------------------------------------------------
    # Median of the first 40% of window levels; drop levels far above
    # it (a restart transient at the very start must not set it).
    cut = max(2, int(math.ceil(m * 0.4)))
    early = levels[:cut]
    base = median(early)
    kept = [lv for lv in early if lv <= base + 0.25]
    if len(kept) >= 2:
        base = median(kept)
    devs = sorted(abs(lv - base) for lv in kept)
    sigma = 1.4826 * _quantile(devs, 0.5) if devs else 0.1
    if sigma < 0.04:
        sigma = 0.04
    elif sigma > 0.15:
        sigma = 0.15

    delta = max(0.15, 2.5 * sigma)
    if delta > 0.28:
        delta = 0.28

    # ---- departure scan ---------------------------------------------------
    # First window whose level leaves the baseline. A step or rise stays
    # away (the windows after it stay elevated); a spike is one elevated
    # window with the windows after it back near baseline. A cycle peak
    # or a restart transient matches neither: it is neither sustained
    # nor a genuine multi-day elevation with recovery.
    dep = -1
    dep_spike = False
    # median local gap, for the restart-gap test below
    _gaps = [t[act_idx[k + 1]] - t[act_idx[k]]
             for k in range(len(act_idx) - 1)]
    _med_gap = median(_gaps) if _gaps else 1.0
    for i in range(1, m):
        if levels[i] <= base + delta:
            continue
        # the next three windows decide sustained vs spike: the tail
        # windows of a bimodal series can sit on the low level and
        # drag the median of all later windows down
        after3 = levels[i + 1:min(m, i + 4)]
        if len(after3) >= 1 and levels[i] > base + 0.35 \
                and median(after3) < base + 0.30:
            # a spike follows continuous sampling; an elevation right
            # after a long inactive gap is a restart transient
            gap_before = starts[i] - t[win_groups[i - 1][-1]] \
                if i >= 1 else 0.0
            if gap_before <= max(7.0, 4.0 * _med_gap):
                dep = i
                dep_spike = True
                break
        if median(levels[i:min(m, i + 3)]) > base + delta \
                and after3 and median(after3) > base + delta * 0.7:
            dep = i
            dep_spike = False
            break
    if dep < 0:
        # A short spike may be split across windows; look for its
        # readings directly before giving up on a departure.
        dep = _spike_cluster(t, y, act_idx, base, starts, sigma)
        if dep >= 0:
            dep_spike = True
    if dep < 0:
        late = median(levels[-3:])
        if late - base > 0.5:
            dep = _first_crossing(centers, levels, base + delta)
        if dep < 0:
            return _tail_or_none(t, y, act, act_idx, base, levels,
                                 centers)
        dep = int(dep)

    # ---- shape + onset -----------------------------------------------------
    onset = _refine_onset(t, y, act, act_idx, base, starts[dep])
    if onset is None:
        onset = centers[dep]

    pre = [i for i in act_idx if t[i] < onset]
    post = [i for i in act_idx if t[i] >= onset]
    confirmed = (len(pre) >= 6 and len(post) >= 7
                 and (t[pre[-1]] - t[pre[0]] >= 10.0 if len(pre) > 1 else False)
                 and (t[post[-1]] - t[post[0]] >= 14.0 if len(post) > 1 else False))
    if not confirmed:
        return _tail_or_none(t, y, act, act_idx, base, levels,
                             centers, dep=dep, onset=onset)

    # shape from post-departure window levels: start at the departure
    # window, not at the onset -- a window straddling the onset holds
    # mostly pre-change readings and would drag the early level down
    post_levels = levels[dep:]
    peak = max(post_levels)
    late = median(post_levels[-3:])
    mid = median(post_levels[:max(1, len(post_levels) // 2)])
    slope = _slope(centers, levels, onset)
    # A noise bump is not a departure: the late level must still sit
    # clearly above baseline (step/rise) or the peak must tower over a
    # recovered late level (spike). A departure found by the spike
    # scans is already a confirmed elevation with recovery, so it is
    # not vetoed by the window-level guards below.
    if dep_spike:
        return "spike_recovery", onset
    if peak - base < 0.30 and late - base < 0.15:
        return _tail_or_none(t, y, act, act_idx, base, levels,
                             centers, dep=dep, onset=onset)
    if peak - base > 0.35 and peak - late > 0.35 \
            and late - base < 0.30:
        return "spike_recovery", onset
    if late - mid > 0.30 and slope > 0.008:
        return "sustained_rise", _rise_onset(
            centers, levels, dep, base, onset)
    if late - base > 0.5 and slope > 0.008 and late - mid > 0.20:
        return "sustained_rise", _rise_onset(
            centers, levels, dep, base, onset)
    if late - base < 0.15:
        return _tail_or_none(t, y, act, act_idx, base, levels,
                             centers, dep=dep, onset=onset)
    return "step_stable", onset


def _restore_low_baseline(t, y, act, floor):
    """Reclassify floor runs that sit close to the surrounding active
    trend as real (low) baseline readings."""
    n = len(t)
    i = 0
    while i < n:
        if not floor[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and floor[j + 1]:
            j += 1
        # run [i, j]; local active level from nearest active readings
        neigh = []
        k = i - 1
        while k >= 0 and len(neigh) < 5:
            if act[k]:
                neigh.append(y[k])
            k -= 1
        k = j + 1
        while k < n and len(neigh) < 10:
            if act[k]:
                neigh.append(y[k])
            k += 1
        if neigh:
            run_med = median(y[i:j + 1])
            if run_med > median(neigh) - 1.2:
                for q in range(i, j + 1):
                    act[q] = True
                    floor[q] = False
        i = j + 1


def _window_level(sorted_ys):
    """Level of one window's sorted log values. When two operating
    levels are present, the values split into two clusters separated by
    a wide gap: the level is the upper cluster's median. Otherwise the
    plain median. A lone glitch cannot move a median. Gaps are tried
    largest first: a glitch reading at the bottom creates the largest
    gap, but its upper group spans both levels, so it is rejected and
    the true split is found. A two-reading upper cluster needs a very
    wide gap (a small upper cluster with a modest gap is noise)."""
    n = len(sorted_ys)
    if n == 0:
        return float("nan")
    gaps = []
    for k in range(n - 1):
        gaps.append((sorted_ys[k + 1] - sorted_ys[k], k))
    gaps.sort(reverse=True)
    for gap, k in gaps:
        if gap <= 0.6:
            break
        upper = sorted_ys[k + 1:]
        upper_n = len(upper)
        if upper_n >= 3 and upper[-1] - upper[0] < 1.0:
            return median(upper)
        if upper_n == 2 and gap > 1.5 and upper[-1] - upper[0] < 1.0:
            return median(upper)
    return median(sorted_ys)


def _first_crossing(centers, levels, thr):
    for i, lv in enumerate(levels):
        if lv > thr:
            return i
    return -1


def _slope(centers, levels, onset):
    xs = []
    ys = []
    for c, lv in zip(centers, levels):
        if c >= onset:
            xs.append(c)
            ys.append(lv)
    if len(xs) < 3:
        return 0.0
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (yy - my) for x, yy in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return num / den


def _rise_onset(centers, levels, dep, base, midpoint_onset):
    """Onset of a sustained rise by a piecewise fit over the window
    levels near the departure: flat at the baseline before tau, then
    linear after it, in log space (exponential rise) or in value space
    (linear rise). The onset is where the fitted post-departure line
    crosses the pre-departure level: the grid search's best tau is only
    defined up to the window spacing, so returning it directly runs
    systematically early. Which space to trust: a log-linear fit
    extrapolates far too early on a linear rise, so the value fit is
    used unless the log fit is clearly better (mean squared relative
    error in value space at least 3x smaller) -- a genuine exponential
    rise. The midpoint walkback keys on the +0.12 crossing and runs
    late when the rise is slow or the departure window lags; the fitted
    crossing corrects that, but never more than 10 days earlier than
    the midpoint, and never later than it."""
    m = len(levels)
    lo_w = max(0, dep - 3)
    hi_w = min(m, dep + 6)
    xs = centers[lo_w:hi_w]
    ys = levels[lo_w:hi_w]
    if len(xs) < 5:
        return midpoint_onset
    c0 = centers[dep - 1] if dep >= 1 else centers[0]
    c1 = centers[min(m - 1, dep + 2)]
    best = {True: None, False: None}  # log_space -> (msre, crossing)

    def _fit(tau, log_space):
        pre = [yy for x, yy in zip(xs, ys) if x < tau]
        post = [(x, yy) for x, yy in zip(xs, ys) if x >= tau]
        if len(pre) < 2 or len(post) < 2:
            return None
        pre_level = sum(pre) / len(pre)
        px = [x for x, _ in post]
        if log_space:
            py = [yy for _, yy in post]
        else:
            py = [math.exp(yy) for _, yy in post]
        n = len(px)
        mx = sum(px) / n
        my = sum(py) / n
        den = sum((x - mx) ** 2 for x in px)
        if den <= 0:
            return None
        s = sum((x - mx) * (yy - my) for x, yy in zip(px, py)) / den
        a = my - s * mx
        if s <= 0:
            return None
        msre = 0.0
        for x, yy in zip(xs, ys):
            if x < tau:
                pred_v = math.exp(pre_level)
            else:
                pv = a + s * x
                pred_v = math.exp(pv) if log_space else pv
            act_v = math.exp(yy)
            if pred_v <= 0 or act_v <= 0:
                return None
            msre += ((pred_v - act_v) / act_v) ** 2
        msre /= len(xs)
        thr = pre_level if log_space else math.exp(pre_level)
        return (msre, (thr - a) / s)

    tau = c0
    while tau <= c1:
        for log_space in (True, False):
            r = _fit(tau, log_space)
            if r is not None and (best[log_space] is None
                                  or r[0] < best[log_space][0]):
                best[log_space] = r
        tau += 1.0
    if best[True] is None and best[False] is None:
        return midpoint_onset
    if best[True] is not None and best[False] is not None:
        # value fit unless the log fit is clearly better
        if best[True][0] * 3.0 < best[False][0]:
            tau = best[True][1]
        else:
            tau = best[False][1]
    elif best[True] is not None:
        tau = best[True][1]
    else:
        tau = best[False][1]
    lo = midpoint_onset - 10.0
    if tau < lo:
        tau = lo
    if tau > midpoint_onset:
        tau = midpoint_onset
    return tau


def _line_sse(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return float("inf")
    s = sum((x - mx) * (yy - my) for x, yy in zip(xs, ys)) / den
    a = my - s * mx
    return sum((yy - (a + s * x)) ** 2 for x, yy in zip(xs, ys))


def _spike_cluster(t, y, act_idx, base, starts, sigma=0.08):
    """A short spike whose readings are split across count windows, so
    no single window level clears the departure threshold. Look for a
    run of at least 3 consecutive active readings clearly elevated,
    with a strong peak, lasting at least 1.5 days, followed by a
    recovery. One low glitch reading inside the run does not break it,
    and a lone high glitch reading just before the run does not start
    it. A restart transient follows a long inactive gap (a restart),
    so require a normal gap before the run. The strong peak must clear
    the background variability: a cycle peak plus noise can reach
    base+0.5 in wild data, so the bar rises with sigma. Returns the
    window index holding the run's first reading, or -1."""
    thr = base + 0.35
    strong = base + max(0.50, 4.0 * sigma)
    n = len(act_idx)
    if n < 10:
        return -1
    gaps = [t[act_idx[k + 1]] - t[act_idx[k]] for k in range(n - 1)]
    med_gap = median(gaps) if gaps else 1.0
    p = 0
    while p < n:
        if y[act_idx[p]] <= thr:
            p += 1
            continue
        # a lone high glitch just before the run: skip it
        if p + 1 < n and y[act_idx[p + 1]] > thr \
                and y[act_idx[p]] - y[act_idx[p + 1]] > 1.5:
            p += 1
            continue
        # build the run, allowing one low glitch reading inside it
        run = []
        q = p
        skipped = 0
        while q < n:
            if y[act_idx[q]] > thr:
                run.append(act_idx[q])
                q += 1
            elif skipped == 0 and y[act_idx[q]] < base - 1.0 \
                    and q + 1 < n and y[act_idx[q + 1]] > thr:
                skipped = 1
                q += 1
            else:
                break
        if len(run) >= 3 and max(y[i] for i in run) > strong \
                and t[run[-1]] - t[run[0]] >= 1.5:
            after = act_idx[q:q + 5]
            rec = [i for i in after if y[i] < base + 0.30]
            gap_before = (t[run[0]] - t[act_idx[p - 1]]
                          if p > 0 else 0.0)
            if len(rec) >= 2 \
                    and gap_before <= max(7.0, 4.0 * med_gap):
                for w in range(len(starts)):
                    if w == len(starts) - 1 or t[run[0]] < starts[w + 1]:
                        return w
                return len(starts) - 1
        p = q if q > p else p + 1
    return -1


def _refine_onset(t, y, act, act_idx, base, lo_bound):
    """Midpoint between the last baseline reading and the first
    persistently elevated reading at or after the departure window's
    start. Searching only from the window start keeps the weekly/daily
    cycle from pulling the onset early. Persistence is judged on the
    next three active readings, which must lie close in time: readings
    across a long inactive gap do not confirm an elevation."""
    thr_hi = base + 0.12
    thr_strong = base + 0.30
    # local sampling interval near the departure (median active gap)
    gaps = []
    for a, b in zip(act_idx, act_idx[1:]):
        if abs(t[b] - lo_bound) < 20.0:
            gaps.append(t[b] - t[a])
    med_gap = median(gaps) if gaps else 1.0
    span_ok = max(6.0, 4.0 * med_gap)
    start = 0
    while start < len(act_idx) and t[act_idx[start]] < lo_bound:
        start += 1

    def _persistent(p):
        """Is the reading at position p the start of a real elevation?
        It is strongly elevated itself, or at least two of the next
        three readings are elevated, or their median is. With recurring
        operating levels the next readings alternate high and low, so a
        median-only test rejects genuine bimodal transitions."""
        i = act_idx[p]
        if y[i] > thr_strong:
            return True
        nxt_idx = act_idx[p + 1:p + 4]
        if len(nxt_idx) < 2:
            return False
        if t[nxt_idx[-1]] - t[i] > span_ok:
            return False
        elev = [j for j in nxt_idx if y[j] > thr_hi]
        if len(elev) >= 2:
            return True
        return median([y[j] for j in nxt_idx]) > thr_hi

    for p in range(start, len(act_idx)):
        i = act_idx[p]
        if y[i] <= thr_hi:
            continue
        if not _persistent(p):
            continue
        # Last baseline reading before i. Walk back at most 10 days
        # through dense sampling (further back is a cycle low, not the
        # transition) -- but the reading immediately before i is the
        # last active reading even across a long inactive gap, so the
        # cap does not apply to it.
        prev = None
        for q in range(p - 1, -1, -1):
            j = act_idx[q]
            if t[i] - t[j] > 10.0 and q < p - 1:
                break
            if y[j] < thr_hi:
                prev = j
                break
        if prev is None:
            return t[i]
        # The transition is between prev and the first persistently
        # elevated reading after it, not necessarily i itself.
        pp = act_idx.index(prev)
        for q in range(pp + 1, p + 1):
            if _persistent(q):
                return (t[prev] + t[act_idx[q]]) / 2.0
        return (t[prev] + t[i]) / 2.0
    return None


def _tail_or_none(t, y, act, act_idx, base, levels, centers,
                  dep=-1, onset=None):
    """No confirmed change: check rule C (a clear upward departure only
    at the very end, 2-5 elevated readings, under 7 days), else
    no_change."""
    thr_hi = base + 0.12
    thr_el = base + 0.30
    # last index (in act_idx order) at baseline
    last_base = -1
    for p, i in enumerate(act_idx):
        if y[i] < thr_hi:
            last_base = p
    if last_base < 0 or last_base >= len(act_idx) - 1:
        return "no_change", None
    tail = act_idx[last_base + 1:]
    if not (2 <= len(tail) <= 5):
        return "no_change", None
    if median([y[i] for i in tail]) <= thr_el:
        return "no_change", None
    # not a restart transient: the departure must follow continuous
    # active sampling, not a long inactive gap, and must not decay
    gap = t[tail[0]] - t[act_idx[last_base]]
    if gap > 3.0:
        return "no_change", None
    if y[tail[-1]] < y[tail[0]] - 0.20:
        return "no_change", None
    # not a return to an earlier high regime: the tail level must not
    # match a level the series already held before the departure. Only
    # windows centered before the tail's first elevated reading count:
    # the tail window itself is not an earlier regime.
    tail_level = median([y[i] for i in tail])
    first_el = tail[0]
    before = [lv for c, lv in zip(centers, levels)
              if c < t[first_el]]
    for lv in before:
        if abs(lv - tail_level) <= 0.15 and lv > base + 0.30:
            return "no_change", None
    last_pre = act_idx[last_base]
    mid = (t[last_pre] + t[first_el]) / 2.0
    if t[act_idx[-1]] - mid < 7.0:
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        names = []
    if not names:
        return 0
    stem = names[0][:-3]
    with open(os.path.join(in_dir, names[0]), "r", encoding="utf-8") as f:
        data = json.load(f)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = classify(t, v)
    if onset is not None:
        onset = float(onset)
        if onset < t[0]:
            onset = float(t[0])
        elif onset > t[-1]:
            onset = float(t[-1])
    os.makedirs(out_dir, exist_ok=True)
    out = {"label": label, "onset_time": onset}
    with open(os.path.join(out_dir, stem + ".out"), "w",
              encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
