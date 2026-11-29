#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (stdlib only)."""
import json, math, os, sys


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    m = n // 2
    return xs[m] if n % 2 else 0.5 * (xs[m - 1] + xs[m])


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return 0.0
    if len(xs) == 1:
        return xs[0]
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def accept_floor(lo_t, hi_t, lo_max):
    """Acceptance test shared by both floor candidates."""
    if not lo_t or not hi_t:
        return False
    lo_span = (min(lo_t), max(lo_t))
    hi_span = (min(hi_t), max(hi_t))
    overlap = min(lo_span[1], hi_span[1]) - max(lo_span[0], hi_span[0])
    if overlap > 2.0:
        return True
    if hi_span[1] - hi_span[0] < 14.0:
        return True
    if lo_max <= 0.2:
        return True
    return False


def find_floor(ts, vs):
    """Return floor threshold or None."""
    n = len(vs)
    order = sorted(range(n), key=lambda i: vs[i])
    sv = [vs[i] for i in order]
    st = [ts[i] for i in order]
    lim = int(0.7 * n)
    best_r, best_i = 0.0, -1
    for i in range(max(0, lim - 1)):
        a, b = sv[i], sv[i + 1]
        if a > 0 and b / a > best_r:
            best_r, best_i = b / a, i
    if best_i >= 0 and best_r >= 5.0:
        cnt = best_i + 1
        if 4 <= cnt <= 0.65 * n:
            thr = 0.5 * (sv[best_i] + sv[best_i + 1])
            lo_t, hi_t = st[:cnt], st[cnt:]
            if accept_floor(lo_t, hi_t, sv[best_i]):
                return thr
    g10 = pct(vs, 0.10)
    thr = min(2.5 * g10, 0.4 * med(vs))
    low = [(ts[i], vs[i]) for i in range(n) if vs[i] < thr]
    if len(low) >= 8:
        lv = [v for _, v in low]
        if min(lv) > 0 and max(lv) / min(lv) <= 2.5:
            lo_t = [t for t, _ in low]
            hi_t = [ts[i] for i in range(n) if vs[i] >= thr]
            if accept_floor(lo_t, hi_t, max(lv)):
                return thr
    return None


def out(label, onset):
    return {"label": label,
            "onset_time": None if onset is None else round(float(onset), 4)}


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outp = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outp, exist_ok=True)
    files = sorted(f for f in os.listdir(inp) if f.endswith(".in"))
    for fn in files:
        stem = fn[:-3]
        try:
            with open(os.path.join(inp, fn), encoding="utf-8") as fh:
                data = json.load(fh)
            res = classify(data["timestamps"], data["values"])
        except Exception:
            res = out("insufficient_data", None)
        with open(os.path.join(outp, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(res) + "\n")


def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return out("insufficient_data", None)
    pairs = sorted(zip(ts, vs))
    ts = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]
    thr = find_floor(ts, vs)
    act = [(t, v) for t, v in zip(ts, vs) if thr is None or v >= thr]
    if len(act) < 15:
        return out("insufficient_data", None)
    if act[-1][0] - act[0][0] < 14.0:
        return out("insufficient_data", None)
    # Glitch removal (timestamps kept for rules A/B/C via `act`).
    clean = []
    m = len(act)
    for i, (t, v) in enumerate(act):
        nb = [act[j][1] for j in range(max(0, i - 4), min(m, i + 5))
              if j != i]
        lm = med(nb)
        if lm <= 0:
            clean.append((t, v))
            continue
        dev = v > 3 * lm or v < lm / 3.0
        ok = False
        if dev and i > 0 and i < m - 1:
            ok = (abs(math.log(act[i - 1][1] / lm)) < 0.45 and
                  abs(math.log(act[i + 1][1] / lm)) < 0.45)
        if not dev or not ok:
            clean.append((t, v))
    # Transient removal: short runs >=1.3x local baseline, early or
    # after a >=7d gap, with return to within 15% (log) afterwards.
    t0, t1 = act[0][0], act[-1][0]
    span = t1 - t0
    drop = set()
    i = 0
    while i < len(clean):
        base = med([v for _, v in clean[max(0, i - 4):i]]) if i else None
        if base is None or base <= 0:
            i += 1
            continue
        j = i
        while j < len(clean) and clean[j][1] >= 1.3 * base:
            j += 1
        run = j - i
        if 1 <= run <= 4:
            early = clean[i][0] <= t0 + 0.12 * span
            gap = (clean[i][0] - clean[i - 1][0]) >= 7.0 if i else False
            if (early or gap) and clean[j - 1][0] - clean[i][0] <= 5.0:
                after = [v for _, v in clean[j:j + 4]]
                if after and abs(math.log(med(after) / base)) <= 0.15:
                    for k in range(i, j):
                        drop.add(k)
                    i = j
                    continue
        i += 1
    if drop:
        clean = [p for k, p in enumerate(clean) if k not in drop]
    if len(clean) < 15:
        return out("insufficient_data", None)
    return classify_clean(act, clean)


def time_bins(clean):
    t0 = clean[0][0]
    span = clean[-1][0] - t0
    nb = 15 if len(clean) >= 45 else (10 if len(clean) >= 25 else 7)
    w = max(1.5, span / nb)
    bins = {}
    for t, v in clean:
        k = int((t - t0) / w)
        bins.setdefault(k, []).append(v)
    vals = {k: med(v) for k, v in bins.items()}
    cnts = {k: len(v) for k, v in bins.items()}
    return t0, w, vals, span, cnts


def classify_clean(act, clean):
    t0, w, bvals, span, cnts = time_bins(clean)
    keys = sorted(bvals)
    rich = [k for k in keys if cnts[k] >= 2]
    use = rich[:3] if len(rich) >= 3 else keys[:3]
    first3 = [bvals[k] for k in use]
    pre = med(first3) if first3 else med([v for _, v in clean])
    if pre <= 0:
        return out("no_change", None)
    dep_t, dep_bin = None, None
    for k in keys:
        if k < 2:
            continue
        lv = bvals[k]
        if lv >= 1.5 * pre:
            dep_t, dep_bin = t0 + (k + 0.5) * w, k
            break
        if lv >= 1.15 * pre:
            nxt = [bvals.get(k + d) for d in range(3)]
            nxt = [x for x in nxt if x is not None]
            if nxt and med(nxt) >= 1.18 * pre:
                dep_t, dep_bin = t0 + (k + 0.5) * w, k
                break
    if dep_t is None:
        run = 0
        for idx, (t, v) in enumerate(clean):
            run = run + 1 if v >= 1.4 * pre else 0
            if run >= 3:
                dep_t = clean[idx - 2][0]
                dep_bin = None
                break
    if dep_t is None:
        return out("no_change", None)
    post = [(t, v) for t, v in clean if t >= dep_t]
    if not post:
        return out("no_change", None)
    pspan = post[-1][0] - post[0][0]
    if pspan <= 0:
        pspan = 1e-9
    tail = [v for t, v in post if t >= post[0][0] + 0.8 * pspan]
    lend = med(tail) if tail else med([v for _, v in post[-5:]])
    mid = [v for t, v in post
           if post[0][0] + 0.35 * pspan <= t <= post[0][0] + 0.65 * pspan]
    lmid = med(mid) if mid else med([v for _, v in post])
    pe = [v for t, v in post
          if post[0][0] + 0.10 * pspan <= t <= post[0][0] + 0.50 * pspan]
    lpe = med(pe) if pe else med([v for _, v in post[:5]])
    post_bins = [v for k, v in bvals.items()
                 if t0 + (k + 0.5) * w >= dep_t]
    peak = max(max(post_bins) if post_bins else 0.0,
               pct([v for _, v in post], 0.85))
    if peak >= 1.5 * pre and peak >= 1.4 * lend and lend <= 1.45 * pre:
        label, thr = "spike_recovery", pre + 0.3 * (peak - pre)
    elif lend / pre >= 1.18 and lend >= 1.2 * lpe:
        label, thr = "sustained_rise", pre * min(1.2, 1 + 0.5 * (lend / pre - 1))
    elif lend / pre >= 1.18:
        label, thr = "step_stable", pre + 0.5 * (lpe - pre)
    else:
        return out("no_change", None)
    onset = None
    for idx, (t, v) in enumerate(clean):
        if v < thr:
            continue
        nxt = [x for _, x in clean[idx + 1:idx + 4]]
        if nxt and med(nxt) >= thr:
            if idx > 0:
                onset = 0.5 * (t + clean[idx - 1][0])
            else:
                onset = t
            break
    if onset is None:
        onset = dep_t
    # Rule C: 2..5 elevated tail readings, midpoint-to-end < 7 days.
    elev = [(t, v) for t, v in clean if t >= onset and v >= 1.18 * pre]
    if 2 <= len(elev) <= 5:
        pre_dep = [t for t, _ in act if t < dep_t]
        if pre_dep:
            midp = 0.5 * (pre_dep[-1] + elev[0][0])
            if act[-1][0] - midp < 7.0:
                return out("insufficient_data", None)
    # Confirmation: pre/post counts and spans.
    pre_c = [(t, v) for t, v in clean if t < onset]
    post_c = [(t, v) for t, v in clean if t >= onset]
    if len(pre_c) < 6 or (pre_c[-1][0] - pre_c[0][0] < 10.0 if len(pre_c) > 1 else True):
        return out("insufficient_data", None)
    pspan_c = post_c[-1][0] - post_c[0][0] if len(post_c) > 1 else 0.0
    if len(post_c) < 7 or pspan_c < 14.0:
        if not (len(elev) >= 6 and pspan_c >= 7.0):
            return out("insufficient_data", None)
    return out(label, onset)


if __name__ == "__main__":
    main()
