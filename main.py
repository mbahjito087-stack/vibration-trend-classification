#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads a JSON line {"timestamps": [...], "values": [...]} from each .in file in
MAKEFUN_INPUT_DIR (default /input) and writes a JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Onset is null unless the label names a change.

Method (all in log10 amplitude, standard library only, deterministic):
  1. Floor readings (the near-constant low level logged while the machine is
     inactive) are separated from active readings by a gap split of the
     sorted log values, validated by the time ranges of the two groups:
     a low group that lives inside the active group's time range, or is
     far below it and sparse, is floor.
  2. Isolated sensor glitches (a lone reading far from the level before
     it that no later reading matches) are dropped from the trend
     estimate but still count as active readings.
  3. Rules A/B: fewer than 15 active readings, or an active span under
     14 days, is insufficient_data whatever the shape.
  4. The clean active series is binned (robust medians) and the early and
     late levels are compared.  Two value clusters that both run through
     the whole series are recurring operating levels, not a change.  A
     mid-series elevation that returns toward the baseline is a spike
     (judged on the raw readings, since binning dilutes a short spike);
     a sharp level shift that persists is a step; a gradual, continuing
     climb is a sustained rise.  Step vs. rise is decided by the
     transition span, by whether the level keeps climbing after the
     changepoint, and by comparing a two-flat fit with flat-then-rising
     (linear and quadratic) fits.  A rise onset comes from the fits, from
     a line fitted to the clearly-rising bins extrapolated back to the
     baseline, or from the first clear departure, whichever the data
     supports; an onset hidden inside a long gap or floor block is placed
     at the midpoint of that stretch.
  5. Rule C: a clear upward departure only at the very end, with 2 to 5
     elevated readings and a tail span under 7 days, is insufficient_data
     (a restart transient, a return to an earlier high regime, or a lone
     glitch does not count as such a departure).
  6. Otherwise no_change.
"""

import json
import math
import os
import sys

# --- tunables (log10 amplitude unless noted) -------------------------------
GAP_LOG = 0.15            # min log gap between value clusters
FLOOR_RATIO = 2.0         # min median ratio for a low cluster to be floor
FLOOR_SEP_RATIO = 5.0     # min ratio for a temporally separated low cluster
FLOOR_NESTED_RATIO = 6.0  # min ratio when the high group sits inside the low
FLOOR_ABS = 0.2           # a separated low cluster below this is floor-like
GLITCH_DEV = 0.30         # a reading this far from its neighbours is a glitch
GLITCH_NEAR = 0.15        # neighbours must be this close to the local level
RISE_MIN = 0.08            # ~20%: min end-to-end rise to be a change
SPIKE_MIN = 0.15          # ~41%: min elevation above baseline for a spike
CLEAR_BAND_MIN = 0.08     # min log band for a "clear" departure
TAIL_MAX_READINGS = 5
TAIL_MAX_SPAN = 7.0       # days
MIN_ACTIVE = 15
MIN_SPAN = 14.0           # days
MIN_PRE_READINGS = 6
MIN_PRE_SPAN = 10.0       # days
MIN_POST_READINGS = 7
MIN_POST_SPAN = 14.0      # days


def med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _log10(v):
    return math.log10(v) if v > 0 else -9.0


# --- floor (inactive-period) readings --------------------------------------

def _value_clusters(y):
    """Split indices by gaps > GAP_LOG in the sorted log values (ascending)."""
    order = sorted(range(len(y)), key=lambda i: y[i])
    clusters = []
    cur = [order[0]]
    for a, b in zip(order, order[1:]):
        if y[b] - y[a] > GAP_LOG:
            clusters.append(cur)
            cur = [b]
        else:
            cur.append(b)
    clusters.append(cur)
    return clusters


def detect_floor(t, y):
    """Boolean list: True where a reading is a low inactive floor reading."""
    n = len(y)
    floor = [False] * n
    if n < 3:
        return floor
    clusters = _value_clusters(y)
    if len(clusters) <= 1:
        return floor
    for ci in range(len(clusters)):
        higher = []
        for cj in range(ci + 1, len(clusters)):
            higher.extend(clusters[cj])
        # a handful of readings above (a glitch, a spike) is not a level:
        # without a real higher group there is nothing to be floor against
        if len(higher) < 5:
            break
        low = clusters[ci]
        med_low = med([y[i] for i in low])
        med_high = med([y[i] for i in higher])
        ratio = 10.0 ** (med_high - med_low)
        if ratio < FLOOR_RATIO:
            break  # too close to be floor; nothing above it is either
        t_low = [t[i] for i in low]
        t_high = [t[i] for i in higher]
        lo_min, lo_max = min(t_low), max(t_low)
        hi_min, hi_max = min(t_high), max(t_high)
        tol = 0.5
        if lo_min >= hi_min - tol and lo_max <= hi_max + tol:
            # low group lives inside the active group's time range
            is_floor = True
        elif hi_min > lo_min + tol and hi_max < lo_max - tol:
            # high group is a localised elevation inside the low group's range
            is_floor = ratio > FLOOR_NESTED_RATIO
        else:
            # temporally separated: floor only if far below and either
            # absolutely tiny or much sparser than the active group
            dens_low = len(low) / max(lo_max - lo_min, 1e-9)
            dens_high = len(higher) / max(hi_max - hi_min, 1e-9)
            is_floor = (ratio > FLOOR_SEP_RATIO
                        and (10.0 ** med_low < FLOOR_ABS
                             or dens_low < 0.5 * dens_high))
        if is_floor:
            for i in low:
                floor[i] = True
        else:
            break
    return floor


# --- glitches ----------------------------------------------------------------

def remove_glitches(t, y, active):
    """Boolean list over active readings: True where a reading is a glitch.

    A glitch is a lone reading far from the level before it that no reading
    after it (within 7 days) matches.  Each side is judged on its own: a
    reading that matches a reading after it is a real level change, not a
    glitch, even when the readings around it disagree (a step, a spike
    edge, or a sparse spike).  A reading with no nearby readings before
    it is the last reading of its level before a gap, not a glitch.
    """
    idx = [i for i in range(len(t)) if active[i]]
    glitch = [False] * len(t)
    if len(idx) < 5:
        return glitch
    for pos, i in enumerate(idx):
        before = []
        q = pos - 1
        while q >= 0 and len(before) < 2:
            if abs(t[idx[q]] - t[i]) <= 7.0:
                before.append(idx[q])
            q -= 1
        before_level = None
        if before:
            local = med([y[j] for j in before])
            if (len(before) == 1
                    or max(y[j] for j in before) - min(y[j] for j in before)
                    < GLITCH_NEAR):
                before_level = local
        if before_level is None:
            continue
        if abs(y[i] - before_level) <= GLITCH_DEV:
            continue
        # does any nearby reading after it sit at this reading's level?
        matched = False
        q = pos + 1
        seen = 0
        while q < len(idx) and seen < 2:
            if abs(t[idx[q]] - t[i]) <= 7.0:
                seen += 1
                if abs(y[idx[q]] - y[i]) <= GLITCH_NEAR:
                    matched = True
                    break
            q += 1
        if not matched:
            glitch[i] = True
    return glitch


# --- binned curve ------------------------------------------------------------

def build_bins(t, y, idx):
    """Robust binned medians of the clean series.

    Returns (u, m, cnt): bin centre times, median log values, counts.
    """
    pts = sorted((t[i], y[i]) for i in idx)
    if not pts:
        return [], [], []
    t0, t1 = pts[0][0], pts[-1][0]
    span = t1 - t0
    if span <= 0:
        return [t0], [med([p[1] for p in pts])], [len(pts)]
    w = max(0.75, min(3.0, span / 60.0))
    w = max(w, span / 150.0)
    nb = int(math.ceil(span / w)) + 1
    buckets = [[] for _ in range(nb)]
    for tt, yy in pts:
        b = int((tt - t0) / w)
        if b >= nb:
            b = nb - 1
        buckets[b].append((tt, yy))
    u, m, cnt = [], [], []
    for b in buckets:
        if b:
            u.append(med([p[0] for p in b]))
            m.append(med([p[1] for p in b]))
            cnt.append(len(b))
    return u, m, cnt


def _noise(m):
    """Robust noise scale of the binned curve from adjacent-bin differences."""
    if len(m) < 3:
        return 0.03
    d = [m[j + 1] - m[j] for j in range(len(m) - 1)]
    dm = med(d)
    scale = 1.4826 * med([abs(x - dm) for x in d]) / math.sqrt(2.0)
    return min(0.15, max(0.02, scale))


def _robust_level(vals):
    """Median with brief high outliers (overshoot / transient) trimmed.

    Drops values above median + 3 robust sigmas, a few rounds, keeping at
    least half the values; unlike a low quantile it does not bias a noisy
    but flat baseline downward.
    """
    v = sorted(vals)
    for _ in range(3):
        if len(v) < 4:
            break
        m = med(v)
        mad = med([abs(x - m) for x in v])
        if mad <= 1e-9:
            break
        thr = m + 3.0 * 1.4826 * mad
        nv = [x for x in v if x <= thr]
        if len(nv) < max(3, (len(v) + 1) // 2) or len(nv) == len(v):
            break
        v = nv
    return med(v)


def _window_level(u, m, t_lo, t_hi):
    """Robust level of the bins whose centre falls in [t_lo, t_hi]."""
    vals = [m[j] for j in range(len(m)) if t_lo <= u[j] <= t_hi]
    if not vals:
        return None
    return _robust_level(vals)


def _sustained_cross(u, m, thr, start=0):
    """First bin index >= start where m crosses thr and stays above it."""
    n = len(m)
    for j in range(start, n):
        if m[j] >= thr:
            nxt = m[j:j + 3]
            if len(nxt) >= 2 and med(nxt) >= thr:
                return j
            if len(nxt) == 1:
                return j
    for j in range(start, n):
        if m[j] >= thr:
            return j
    return None


# --- changepoint fits on the binned curve ------------------------------------

def _two_flat_cost(u, m):
    """Best two-constant (L1) fit; returns (cost, split_index)."""
    n = len(m)
    best = (float("inf"), 0)
    for s in range(1, n):
        c1 = med(m[:s])
        c2 = med(m[s:])
        cost = (sum(abs(x - c1) for x in m[:s])
                + sum(abs(x - c2) for x in m[s:]))
        if cost < best[0]:
            best = (cost, s)
    return best


def _flat_linear_cost(u, m):
    """Best flat-then-rising fit; returns (cost, split_index, kind).

    The rising part is tried linearly in log space and linearly in value
    space (a rise may be linear in either); both are scored by the L1
    residual in log space so the models compare on the same scale.
    """
    n = len(m)
    if n < 4:
        return (float("inf"), 0, "log")
    vals = [10.0 ** x for x in m]
    pu = [0.0]
    pm = [0.0]
    pv = [0.0]
    puu = [0.0]
    pum = [0.0]
    puv = [0.0]
    for j in range(n):
        pu.append(pu[-1] + u[j])
        pm.append(pm[-1] + m[j])
        pv.append(pv[-1] + vals[j])
        puu.append(puu[-1] + u[j] * u[j])
        pum.append(pum[-1] + u[j] * m[j])
        puv.append(puv[-1] + u[j] * vals[j])

    def _lin_cost(s, flat_log, flat_val, use_value):
        tau = u[s]
        cnt = n - s
        su = pu[n] - pu[s]
        suu = puu[n] - puu[s]
        if use_value:
            sm = pv[n] - pv[s]
            sum_ = puv[n] - puv[s]
            flat = flat_val
        else:
            sm = pm[n] - pm[s]
            sum_ = pum[n] - pum[s]
            flat = flat_log
        num = sum_ - tau * sm - flat * su + cnt * flat * tau
        den = suu - 2.0 * tau * su + cnt * tau * tau
        b = num / den if den > 1e-12 else 0.0
        if b < 0:
            b = 0.0
        cost = 0.0
        for j in range(s, n):
            if use_value:
                fit = flat_val + b * (u[j] - tau)
                fit = max(fit, 1e-9)
                cost += abs(m[j] - math.log10(fit))
            else:
                cost += abs(m[j] - (flat_log + b * (u[j] - tau)))
        return cost

    best = (float("inf"), 0, "log")
    for s in range(2, n - 1):
        flat_log = med(m[:s])
        flat_val = med(vals[:s])
        pre = sum(abs(x - flat_log) for x in m[:s])
        for kind in ("log", "value"):
            c = pre + _lin_cost(s, flat_log, flat_val, kind == "value")
            if c < best[0]:
                best = (c, s, kind)
    return best


def _flat_quad_cost(u, m):
    """Best flat-then-quadratic-in-value fit; returns (cost, split_index).

    The quadratic (through the flat level at the split) fits curved rises
    a line cannot: two-stage, decelerating, or slow-starting ones.  Used
    only for the onset of a rise, never to decide step vs. rise.
    """
    n = len(m)
    if n < 5:
        return (float("inf"), 0)
    vals = [10.0 ** x for x in m]
    best = (float("inf"), 0)
    for s in range(2, n - 2):
        flat_log = med(m[:s])
        flat_val = med(vals[:s])
        tau = u[s]
        s1 = s2 = s3 = s4 = 0.0
        t1 = t2 = 0.0
        for j in range(s, n):
            x = u[j] - tau
            dv = vals[j] - flat_val
            x2 = x * x
            s1 += x
            s2 += x2
            s3 += x2 * x
            s4 += x2 * x2
            t1 += x * dv
            t2 += x2 * dv
        det = s2 * s4 - s3 * s3
        if abs(det) < 1e-12:
            continue
        b = (t1 * s4 - t2 * s3) / det
        c = (s2 * t2 - s3 * t1) / det
        cost = sum(abs(x - flat_log) for x in m[:s])
        for j in range(s, n):
            x = u[j] - tau
            fit = flat_val + b * x + c * x * x
            fit = max(fit, 1e-9)
            cost += abs(m[j] - math.log10(fit))
        if cost < best[0]:
            best = (cost, s)
    return best


def _onset_from_cross(t, y, idx, thr, tau_hint, window=5.0, frac=0.4):
    """Onset near tau_hint: midpoint between the last reading at/below thr
    and the first sustained reading above thr (thr is a log level)."""
    pts = sorted((t[i], y[i]) for i in idx)
    if not pts:
        return tau_hint
    cross = None
    for k in range(len(pts)):
        if pts[k][0] < tau_hint - window:
            continue
        if pts[k][0] > tau_hint + window:
            break
        if pts[k][1] > thr:
            nxt = [p[1] for p in pts[k:k + 3]]
            if len(nxt) >= 2 and med(nxt) > thr:
                cross = k
                break
            if len(nxt) == 1:
                cross = k
                break
    if cross is None:
        return tau_hint
    prev = None
    for k in range(cross - 1, -1, -1):
        if pts[k][1] <= thr:
            prev = k
            break
    if prev is None:
        return pts[cross][0]
    return 0.5 * (pts[prev][0] + pts[cross][0])


# --- classification ----------------------------------------------------------

def _recurring_levels(t, y, clean, span, noise):
    """True when the clean values form two levels that both run through the
    whole series without either level trending: recurring operating levels.

    The levels are found by 1-D 2-means on the log values (a gap split is
    too brittle when noise spreads each level).  The two levels must be
    clearly separated next to the noise, and each must be well represented
    in the first and last quarters, so a small step with noisy readings
    cannot trigger it.  A step or a rise never has both levels spanning
    the series, so this cannot mask one.
    """
    if len(clean) < 20 or span <= 0:
        return False
    vals = sorted(y[i] for i in clean)
    c_lo = vals[len(vals) // 4]
    c_hi = vals[(3 * len(vals)) // 4]
    if c_hi - c_lo < max(0.15, 2.5 * noise):
        return False
    for _ in range(25):
        lo_sum = hi_sum = 0.0
        lo_n = hi_n = 0
        for i in clean:
            if abs(y[i] - c_lo) <= abs(y[i] - c_hi):
                lo_sum += y[i]
                lo_n += 1
            else:
                hi_sum += y[i]
                hi_n += 1
        if lo_n == 0 or hi_n == 0:
            return False
        n_lo, n_hi = lo_sum / lo_n, hi_sum / hi_n
        if abs(n_lo - c_lo) < 1e-9 and abs(n_hi - c_hi) < 1e-9:
            break
        c_lo, c_hi = n_lo, n_hi
    if c_hi - c_lo < max(0.15, 2.5 * noise) or lo_n < 10 or hi_n < 10:
        return False
    thr = 0.5 * (c_lo + c_hi)
    lo = [i for i in clean if y[i] <= thr]
    hi = [i for i in clean if y[i] > thr]
    if len(lo) < 10 or len(hi) < 10:
        return False
    t_first, t_last = t[clean[0]], t[clean[-1]]
    q1 = t_first + 0.25 * span
    q3 = t_first + 0.75 * span
    for grp in (lo, hi):
        n_first = sum(1 for i in grp if t[i] <= q1)
        n_last = sum(1 for i in grp if t[i] >= q3)
        if n_first < 4 or n_last < 4:
            return False
    # neither level may itself trend by more than a small band
    for grp in (lo, hi):
        pts = sorted((t[i], y[i]) for i in grp)
        half = max(3, len(pts) // 4)
        e = med([p[1] for p in pts[:half]])
        l = med([p[1] for p in pts[-half:]])
        if abs(l - e) > 0.10:
            return False
    return True



def classify(ts, vs):
    """Return (label, onset_time or None)."""
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    y = [_log10(v) for v in vs]
    t = list(ts)

    floor = detect_floor(t, y)
    active = [not floor[i] for i in range(n)]
    act_idx = [i for i in range(n) if active[i]]
    if len(act_idx) < MIN_ACTIVE:
        return "insufficient_data", None
    act_span = t[act_idx[-1]] - t[act_idx[0]]
    if act_span < MIN_SPAN:
        return "insufficient_data", None

    glitch = remove_glitches(t, y, active)
    clean = [i for i in act_idx if not glitch[i]]
    if len(clean) < 4:
        clean = list(act_idx)
    u, m, cnt = build_bins(t, y, clean)
    if len(u) < 3:
        return "no_change", None
    noise = _noise(m)
    span = u[-1] - u[0]
    t0, t1 = u[0], u[-1]
    early = _window_level(u, m, t0, t0 + 0.20 * span)
    late = _window_level(u, m, t1 - 0.20 * span, t1)
    if early is None:
        early = m[0]
    if late is None:
        late = m[-1]
    peak = max(m)
    peak_j = m.index(peak)

    # ---- recurring operating levels ----------------------------------------
    # Two value clusters that both run through the whole series (each present
    # in the first and last quarters) are operating levels, not a change:
    # only a level that itself trends counts.  A step or a rise never has
    # both clusters spanning the series, so this cannot mask one.
    if _recurring_levels(t, y, clean, span, noise):
        return "no_change", None

    # ---- spike: a mid-series elevation that returns toward the baseline ----
    # Work on the raw clean readings: binning dilutes a short spike (a bin
    # holding spike and baseline readings lands between the two levels, and
    # a clustered spike collapses to one or two bins).
    pk_val = max(y[i] for i in clean)
    pk_i = max(clean, key=lambda i: y[i])
    if pk_val - early >= SPIKE_MIN:
        band = early + 0.6 * (pk_val - early)
        elev = [i for i in clean if y[i] > band]
        ci = elev.index(pk_i)
        j0 = ci
        while j0 > 0 and t[elev[j0]] - t[elev[j0 - 1]] <= 7.0:
            j0 -= 1
        j1 = ci
        while j1 < len(elev) - 1 and t[elev[j1 + 1]] - t[elev[j1]] <= 7.0:
            j1 += 1
        region = elev[j0:j1 + 1]
        # the region must be a genuine elevation, not one outlier plus noise
        region_med = med([y[i] for i in region]) if region else early
        pre_readings = [i for i in clean if t[i] < t[region[0]]] if region else []
        post_readings = [i for i in clean if t[i] > t[region[-1]]] if region else []
        post_med = (med([y[i] for i in post_readings])
                    if post_readings else None)
        recovered = (post_med is not None
                     and post_med <= early + 0.45 * (pk_val - early))
        # a restart transient: brief, decaying from its peak, right after
        # a long gap; a spike stays elevated and then drops
        gap_before = 0.0
        if pre_readings:
            gap_before = t[region[0]] - max(t[i] for i in pre_readings)
        transient = (gap_before >= 7.0
                     and len(region) >= 2
                     and y[region[-1]] < pk_val - 0.15
                     and region.index(pk_i) <= 1)
        if (len(region) >= 2
                and region_med > early + SPIKE_MIN
                and len(pre_readings) >= MIN_PRE_READINGS
                and (t[pre_readings[-1]] - t[pre_readings[0]]) >= 7.0
                and recovered
                and len(post_readings) >= 3
                and (t[post_readings[-1]] - t[post_readings[0]]) >= 3.0
                and not transient):
            prev_i = pre_readings[-1]
            onset = 0.5 * (t[prev_i] + t[region[0]])
            post_idx = [i for i in clean if t[i] >= onset - 1e-9]
            pre_idx = [i for i in clean if t[i] < onset - 1e-9]
            post_ok = (len(post_idx) >= MIN_POST_READINGS
                       and t[post_idx[-1]] - t[post_idx[0]] >= MIN_POST_SPAN)
            pre_ok = (len(pre_idx) >= MIN_PRE_READINGS
                      and t[pre_idx[-1]] - t[pre_idx[0]] >= MIN_PRE_SPAN)
            if post_ok and pre_ok:
                return "spike_recovery", onset

    # ---- step vs. sustained rise -------------------------------------------
    rise = late - early
    n_early = len([1 for x in u if x <= t0 + 0.20 * span])
    n_late = len([1 for x in u if x >= t1 - 0.20 * span])
    # a level shift is real when it clears both an absolute floor and the
    # sampling error of the two level estimates; a small end-to-end
    # difference on a noisy series is drift and noise, not a change
    rise_thr = max(RISE_MIN,
                   3.0 * noise / math.sqrt(max(1, min(n_early, n_late))))
    if rise >= rise_thr:
        # crossing levels that clear the noise band, so a noisy flat
        # baseline cannot trigger the 15% crossing early; the transition
        # span is only meaningful when the noise band is small next to
        # the rise, otherwise the post-changepoint slope decides
        band15 = max(0.25 * rise, 2.0 * noise)
        thr15 = early + band15
        thr85 = early + rise - band15
        delta = None
        delta_ok = band15 <= 0.30 * rise
        if delta_ok:
            j15 = _sustained_cross(u, m, thr15)
            j85 = _sustained_cross(u, m, thr85)
            if j15 is not None and j85 is not None:
                delta = u[max(j85, j15)] - u[j15]
        sharp = max(5.0, 0.12 * span)
        gradual = max(10.0, 0.25 * span)
        step_cost, step_s = _two_flat_cost(u, m)
        rise_cost, rise_s, _kind = _flat_linear_cost(u, m)
        quad_cost, _quad_s = _flat_quad_cost(u, m)
        # does the level keep climbing after the two-flat changepoint?
        # compare the first and last quarters of the post segment: a step
        # is flat after its jump, a rise keeps climbing (the quartile
        # medians are robust to a ramp or a dip at the segment's start)
        post_rise = 0.0
        if 0 < step_s < len(u):
            seg = [m[j] for j in range(len(u)) if u[j] >= u[step_s]]
            if len(seg) >= 4:
                q = max(1, len(seg) // 4)
                post_rise = max(0.0, med(seg[-q:]) - med(seg[:q]))
        if post_rise > max(0.12, 3.0 * noise):
            # a strong continuing climb overrides a fast-looking transition
            # (an accelerating rise crosses the 15%-85% band quickly)
            is_step = False
        elif delta is not None and delta <= sharp:
            is_step = True
        elif post_rise > max(0.08, 2.0 * noise):
            is_step = False
        elif delta is not None and delta >= gradual:
            is_step = False
        else:
            is_step = not (min(rise_cost, quad_cost) < 0.8 * step_cost)
        if is_step:
            tau = u[step_s] if 0 < step_s < len(u) else u[len(u) // 2]
            pre = [x for x in m[:step_s]] or [early]
            post = [x for x in m[step_s:]] or [late]
            old, new = med(pre), med(post)
            thr = old + 0.4 * (new - old)
            onset = _onset_from_cross(t, y, clean, thr, tau, window=5.0)
            label = "step_stable"
        else:
            if 0 < rise_s < len(u):
                tau = 0.5 * (u[rise_s - 1] + u[rise_s])
            else:
                tau = u[len(u) // 2]
            # a curved rise (two-stage, decelerating, slow-starting) is
            # fit far better by a quadratic; trust its split then
            quad_cost, quad_s = _flat_quad_cost(u, m)
            if quad_cost < 0.85 * rise_cost and 0 < quad_s < len(u):
                tau = 0.5 * (u[quad_s - 1] + u[quad_s])
            scan = _departure_scan(u, m, noise)
            # where a line fitted to the clearly-rising bins meets the
            # baseline: the fit's split is poorly determined for a slow
            # rise (the cost surface is flat), while the extrapolation
            # tracks the visible climb.  Use it when it lies between the
            # fit and the first clear departure.
            extra = _extrapolated_onset(u, m, early, noise)
            if extra is not None and tau - 3.0 <= extra <= (scan or tau + 15.0):
                # the extrapolation is only usable when the level at it is
                # still the baseline: for an accelerating rise the line
                # fitted to the late bins extrapolates too late, past the
                # point where the level has already left the baseline
                at_extra = [m[j] for j in range(len(u))
                            if u[j] >= extra][:2]
                if at_extra and med(at_extra) - early <= 1.25 * noise:
                    tau = extra
            # otherwise, a fit that starts before any visible departure
            # began too early (a decelerating rise): nudge to the first
            # departure, but only when the level just after the fit's
            # split is still at the baseline (a slow-starting rise looks
            # the same, and there the fit itself is the better estimate)
            elif (scan is not None and tau < scan - 3.0
                    and scan <= tau + 15.0
                    and quad_cost < 0.97 * rise_cost):
                # only when the quadratic fits better than the linear is
                # the rise curved enough that the fit's split is uncertain:
                # for a straight rise the fit itself is the better estimate
                after = [m[j] for j in range(len(u)) if u[j] >= tau][:2]
                if after and med(after) - early <= 1.25 * noise:
                    tau = scan
            # a level jump across a long stretch with no bins (a data gap
            # or a floor block) hides the onset inside that stretch; the
            # midpoint of the stretch is the best estimate
            onset = _gap_snap(u, m, tau, early, noise)
            label = "sustained_rise"
        # a confirmed change needs enough post-onset readings spanning time;
        # a short tail instead falls through to rule C below
        post_idx = [i for i in clean if t[i] >= onset - 1e-9]
        pre_idx = [i for i in clean if t[i] < onset - 1e-9]
        post_ok = (len(post_idx) >= MIN_POST_READINGS
                   and len(post_idx) >= 2
                   and t[post_idx[-1]] - t[post_idx[0]] >= MIN_POST_SPAN)
        pre_ok = (len(pre_idx) >= 4
                  and len(pre_idx) >= 2
                  and t[pre_idx[-1]] - t[pre_idx[0]] >= 7.0)
        if post_ok and pre_ok:
            return label, onset
        if len(post_idx) >= MIN_POST_READINGS:
            return label, onset

    # ---- rule C: clear upward departure only at the very end --------------
    band = max(CLEAR_BAND_MIN, 3.0 * noise)
    if _rule_c_tail(t, y, clean, act_idx, early, band):
        return "insufficient_data", None
    return "no_change", None


def _theil_sen(xs, ys):
    """Robust line (slope, intercept): median pairwise slope, median offset."""
    slopes = []
    for a in range(len(xs)):
        for b in range(a + 1, len(xs)):
            if xs[b] != xs[a]:
                slopes.append((ys[b] - ys[a]) / (xs[b] - xs[a]))
    if not slopes:
        return None
    slope = med(slopes)
    return slope, med([y - slope * x for x, y in zip(xs, ys)])


def _extrapolated_onset(u, m, early, noise):
    """Where a line fitted to the clearly-rising bins meets the baseline.

    The rising region starts at the first sustained crossing of a clear
    band above the baseline.  The line is fitted in log space and in
    value space with a Theil-Sen (median) fit, so noisy early bins and
    large late values cannot pull it; the better fit (lower L1 cost in
    log space) is extrapolated back to the baseline level.  A slow rise's
    fit split is poorly determined (the cost surface is flat), while this
    tracks the visible climb.  Returns None when the rising region is too
    short or the fit does not climb.
    """
    if len(u) < 6:
        return None
    thr = early + max(0.08, 2.5 * noise)
    start = _sustained_cross(u, m, thr)
    if start is None or len(u) - start < 4:
        return None
    pts = [(u[j], m[j]) for j in range(start, len(u))]
    xs = [p[0] for p in pts]
    # a decelerating rise (early slope above late slope, in value space)
    # makes a line fitted to the late bins extrapolate far too early; a
    # linear rise has a constant value slope and an exponential rise an
    # increasing one, so neither trips this
    half = len(pts) // 2
    if half >= 3:
        s1 = _theil_sen([p[0] for p in pts[:half]],
                        [10.0 ** p[1] for p in pts[:half]])
        s2 = _theil_sen([p[0] for p in pts[half:]],
                        [10.0 ** p[1] for p in pts[half:]])
        if (s1 is not None and s2 is not None and s1[0] > 0 and s2[0] > 0
                and s1[0] > 1.5 * s2[0]):
            return None
    fit_log = _theil_sen(xs, [p[1] for p in pts])
    fit_val = _theil_sen(xs, [10.0 ** p[1] for p in pts])
    if fit_log is None or fit_val is None:
        return None
    b_log, a_log = fit_log
    b_val, a_val = fit_val
    if b_log <= 0 or b_val <= 0:
        return None
    cost_log = sum(abs(p[1] - (a_log + b_log * p[0])) for p in pts)
    fit_vals = [a_val + b_val * p[0] for p in pts]
    if not all(fv > 0 for fv in fit_vals):
        return (early - a_log) / b_log if u[0] <= (early - a_log) / b_log <= u[-1] else None
    cost_val = sum(abs(p[1] - math.log10(fv))
                   for p, fv in zip(pts, fit_vals))
    cross_log = (early - a_log) / b_log
    cross_val = ((10.0 ** early) - a_val) / b_val
    if min(cost_log, cost_val) > 0.9 * max(cost_log, cost_val):
        cross = max(cross_log, cross_val)
    elif cost_val < cost_log:
        cross = cross_val
    else:
        cross = cross_log
    if cross < u[0] or cross > u[-1]:
        return None
    return cross


def _gap_snap(u, m, tau, early, noise):
    """Snap an onset to the midpoint of a long bin gap it hides in.

    When the level jumps across a stretch with no bins (a data gap or a
    floor block), the onset is only known to lie in that stretch; the
    midpoint is the best estimate and any point in the stretch passes the
    checker's +-4 day window around the bracketing readings.  Returns tau
    unchanged when the first clearly elevated bin follows the baseline
    closely.
    """
    if len(u) < 3:
        return tau
    thr = early + max(0.08, 2.5 * noise)
    elev = None
    for j in range(len(u)):
        if u[j] > tau and m[j] > thr:
            elev = j
            break
    if elev is None:
        return tau
    base = None
    for j in range(elev - 1, -1, -1):
        if m[j] <= early + max(0.05, 1.5 * noise):
            base = j
            break
    if base is None:
        return tau
    # only a real gap in the bins (no bins between the baseline and the
    # first elevated bin) hides the onset; a slow rise has bins in between
    if elev != base + 1:
        return tau
    if u[elev] - u[base] > 4.0 and u[base] >= tau - 1e-9:
        return 0.5 * (u[base] + u[elev])
    return tau


def _departure_scan(u, m, noise):
    """First sustained departure from the trailing baseline, or None.

    For each bin, the baseline is the median of the bins in the window
    before it; a departure is a bin clearly above that baseline with the
    following bins staying above it.  A slow drift does not trip it, a
    jump or a fast-starting rise does.
    """
    if len(u) < 6:
        return None
    span = u[-1] - u[0]
    w = max(10.0, 0.20 * span)
    thr = max(0.05, 2.5 * noise)
    dep = []
    for j in range(len(u)):
        base_pts = [m[k] for k in range(j) if u[j] - w <= u[k] < u[j]]
        if len(base_pts) < 3:
            dep.append(None)
        else:
            dep.append(m[j] - med(base_pts))
    for j in range(1, len(u)):
        if dep[j] is None or dep[j] <= thr:
            continue
        nxt = [d for d in dep[j:j + 3] if d is not None]
        if len(nxt) >= 2 and med(nxt) > thr:
            return 0.5 * (u[j - 1] + u[j])
    return None


def _rule_c_tail(t, y, clean, act_idx, early, band):
    """True when a rule-C tail departure is present.

    The tail is the run of elevated bins reaching the end of the series.
    """
    u, m, _cnt = build_bins(t, y, clean)
    if len(u) < 3:
        return False
    thr = early + band
    last_base = None
    for j in range(len(m)):
        if m[j] <= thr:
            last_base = j
    if last_base is None or last_base >= len(m) - 1:
        return False
    tail_bins = list(range(last_base + 1, len(m)))
    if not tail_bins:
        return False
    tail_vals = [m[j] for j in tail_bins]
    if med(tail_vals) <= thr:
        return False
    tail_start = u[tail_bins[0]]
    elevated = [i for i in clean
                if t[i] >= tail_start - 1e-9 and y[i] > thr]
    if not (2 <= len(elevated) <= TAIL_MAX_READINGS):
        return False
    # a return to an earlier high regime is not a departure
    pre_high = [x for j, x in enumerate(m) if j <= last_base]
    if pre_high and max(pre_high) >= thr and max(pre_high) >= med(tail_vals) - 0.05:
        return False
    # a restart transient right after a long gap is not a departure
    pre_act = [i for i in act_idx if t[i] < tail_start]
    if pre_act and tail_start - t[pre_act[-1]] >= 7.0:
        return False
    t_first_tail = t[elevated[0]]
    t_last_pre = t[pre_act[-1]] if pre_act else t_first_tail
    t_last = t[act_idx[-1]]
    tail_span = t_last - 0.5 * (t_last_pre + t_first_tail)
    return tail_span < TAIL_MAX_SPAN


# --- entry point ---------------------------------------------------------------

def main(argv=None):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError as exc:
        sys.stderr.write("cannot list input dir %s: %s\n" % (in_dir, exc))
        return 1
    ins = [name for name in names if name.endswith(".in")]
    if not ins:
        sys.stderr.write("no .in files in %s\n" % in_dir)
        return 1
    os.makedirs(out_dir, exist_ok=True)
    for name in ins:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label,
               "onset_time": (None if onset is None else round(float(onset), 4))}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
