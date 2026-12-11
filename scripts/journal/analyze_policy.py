"""Make-or-break: does an uncertainty-driven capture policy beat fixed capture settings and compute fixes at equal latency?

    python -m scripts.journal.analyze_policy --set pope --model llava-1.5-7b --dir capture_full [--vlm-ms 60]

Unit = one (image, question, scene); scene = (light, speed). Labels: POPE gold. Latency of an answer =
capture time (frames x exposure) + model passes x VLM_MS (+ DAE_MS for restoration).
Methods (all evaluated on held-out images, 2-fold image CV for anything tuned):
  fixed        one capture setting for every scene                                  -> Pareto envelope
  sensor-fixed best setting per scene, chosen on the other fold under a latency budget (exposure meter + IMU)
  compute      VCD (2 passes), DAE restore (1 pass + DAE), multi-view mean margin (6 passes), at single shots
  policy-raw   per scene exposure t*, burst grows 1->2->4->8->16 aligned frames, stop when |m| >= tau
  policy-snr   same, stop when a calibrated P(correct | m, k, log photons) >= p (logistic fit on the other fold)
Reports accuracy (threshold 0) and AUROC per method at matched mean latency, and the selective-prediction AUROC of
|m| vs the calibrated confidence in dark scenes (is the model 'confidently wrong' in the dark?).
"""
import argparse
import json
import re
import zlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from scripts.journal import protocol as P
from src.paths import REPO_ROOT

PAT = re.compile(r"L(?P<light>[\d.]+)_v(?P<speed>[\d.]+)_t(?P<t>[\d.]+)_n(?P<n>\d+)_(?P<fusion>[a-z]+)(?:__(?P<x>\w+))?")
KS = (1, 2, 4, 8, 16)


def load(a):
    d = P.JOURNAL_ROOT / a.set / a.model / a.dir
    files = sorted(d.glob("shard*/rows.jsonl")) or [d / "rows.jsonl"]
    df = pd.DataFrame([json.loads(l) for f in files if (f.parent / "DONE").exists() or f.parent == d
                       for l in open(f) if l.strip()])
    p = df.cond.str.extract(PAT)
    for c in ("light", "speed", "t"):
        df[c] = p[c].astype(float)
    df["n"], df["fusion"], df["x"] = p["n"].astype(int), p["fusion"], p["x"].fillna("")
    gold = {}
    for s in P.SPLITS:
        for q in P.questions(a.set, s):
            gold[(q["image"], q["text"])] = q["label"] == "yes"
    df["gold"] = [gold[k] for k in zip(df.image, df.text)]
    df["fold"] = [zlib.crc32(i.encode()) % 2 for i in df.image]
    return df


def metrics(m, g):
    return dict(acc=float(((m > 0) == g).mean()), auroc=P.auroc(m, g))


def vcd(real, neg, alpha=1.0, beta=0.1):
    m = (1 + alpha) * (real.yes - real.no) - alpha * (neg.yes - neg.no)
    cut = np.log(beta) + real.top
    m = np.where(real.no < cut, np.inf, m)
    m = np.where(real.yes < cut, -np.inf, m)
    return P.decision_score(m, (real.yes - real.no).to_numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="pope")
    ap.add_argument("--model", default="llava-1.5-7b")
    ap.add_argument("--dir", default="capture_full")
    ap.add_argument("--vlm-ms", type=float, default=60.0, help="latency of one model pass (A100 LLaVA ~60 ms)")
    ap.add_argument("--dae-ms", type=float, default=10.0)
    a = ap.parse_args()
    df = load(a)
    print(f"{df.image.nunique()} images, {len(df)} rows", flush=True)
    key = ["image", "text", "light", "speed"]
    cap = df[df.x == ""]
    moving = cap.speed > 0
    cap = cap[(~moving & (cap.fusion != "aligned")) | (moving & (cap.fusion != "naive")) | (cap.n == 1)]
    cap = cap.assign(lat=cap.t * cap.n + a.vlm_ms)
    out = []

    # ---- fixed settings (same for every scene) ----
    fx = cap.groupby(["t", "n"]).apply(lambda g: pd.Series({**metrics(g.m.to_numpy(), g.gold.to_numpy()),
                                                            "lat": g.lat.mean()}))
    for (t, n), r in fx.iterrows():
        out.append(dict(method="fixed", setting=f"t{t:g}_n{n}", **r))

    # ---- sensor-aware fixed: per scene best setting under budget, chosen on the other fold ----
    per = cap.groupby(["light", "speed", "t", "n", "fold"]).apply(
        lambda g: pd.Series(dict(acc=((g.m > 0) == g.gold).mean(), lat=g.lat.mean()))).reset_index()
    for B in (40, 70, 100, 130, 200, 330):
        rows = []
        for f in (0, 1):
            tr = per[(per.fold != f) & (per.lat <= B)]
            best = tr.loc[tr.groupby(["light", "speed"]).acc.idxmax(), ["light", "speed", "t", "n"]]
            te = cap[cap.fold == f].merge(best, on=["light", "speed", "t", "n"])
            rows.append(te)
        te = pd.concat(rows)
        out.append(dict(method="sensor-fixed", setting=f"B{B}", **metrics(te.m.to_numpy(), te.gold.to_numpy()),
                        lat=te.lat.mean()))

    # ---- compute arm on single shots ----
    single = df[(df.n == 1)]
    base = single[single.x == ""].set_index(key + ["t"])
    for name, passes, extra in (("vcd", 2, 0), ("dae", 1, a.dae_ms), ("multiview", 6, a.dae_ms)):
        for t in sorted(single.t.unique()):
            b = base.xs(t, level="t")
            if name == "vcd":
                neg = single[(single.x == "vcdneg") & (single.t == t)].set_index(key)
                j = b.join(neg, rsuffix="_n", how="inner")
                m = vcd(j[["yes", "no", "top"]], j[["yes_n", "no_n"]].rename(columns=lambda c: c[:-2]))
                g = j.gold.to_numpy()
            elif name == "dae":
                d = single[(single.x == "dae") & (single.t == t)].set_index(key)
                if d.empty:
                    continue
                m, g = d.m.to_numpy(), d.gold.to_numpy()
            else:
                vs = single[single.x.isin(["blur1", "blur2", "blur3", "hflip", "dae"]) & (single.t == t)]
                if vs.empty:
                    continue
                mv = pd.concat([vs, b.reset_index().assign(x="orig")]).groupby(key).agg(m=("m", "mean"),
                                                                                    gold=("gold", "first"),
                                                                                    k=("m", "size"))
                mv = mv[mv.k == 6]
                m, g = mv.m.to_numpy(), mv.gold.to_numpy()
            out.append(dict(method=name, setting=f"t{t:g}", **metrics(m, g), lat=t + passes * a.vlm_ms + extra))

    # ---- sequential policies ----
    seq = cap.pivot_table(index=key + ["t", "fold", "gold"], columns="n", values="m").dropna().reset_index()
    seq = seq[[c for c in seq.columns if c not in KS] + [k for k in KS if k in seq.columns]]
    ks = [k for k in KS if k in seq.columns]
    photons = lambda light, t, k: np.log(light * t * k)

    def run_policy(s, conf_fn, thr):
        """Stop at the first k whose confidence >= thr; returns final margin, frames, passes."""
        M = np.stack([s[k].to_numpy() for k in ks], 1)
        C = np.stack([conf_fn(s, k, s[k].to_numpy()) for k in ks], 1)
        stop = np.argmax(np.c_[C[:, :-1] >= thr, np.ones(len(s), bool)], 1)
        i = np.arange(len(s))
        return M[i, stop], np.array(ks)[stop], stop + 1

    for t_mode in ("per-scene", *sorted(seq.t.unique())):
        for kind in ("raw", "snr"):
            for thr in ((0.5, 1, 2, 3, 4, 6) if kind == "raw" else (0.6, 0.7, 0.8, 0.85, 0.9, 0.95)):
                res = []
                for f in (0, 1):
                    tr, te = seq[seq.fold != f], seq[seq.fold == f]
                    if t_mode == "per-scene":   # exposure per scene: best single-frame accuracy on the other fold
                        acc1 = tr.assign(c=(tr[1] > 0) == tr.gold).groupby(["light", "speed", "t"]).c.mean().reset_index()
                        bt = acc1.loc[acc1.groupby(["light", "speed"]).c.idxmax(), ["light", "speed", "t"]]
                        tr, te = tr.merge(bt), te.merge(bt)
                    else:
                        tr, te = tr[tr.t == t_mode], te[te.t == t_mode]
                    if kind == "raw":
                        conf = lambda s, k, m: np.abs(m)
                    else:
                        X = lambda s, k, m: np.c_[m, np.abs(m), np.full(len(m), photons(1, 1, k)),
                                                  photons(s.light.to_numpy(), s.t.to_numpy(), k),
                                                  np.abs(m) * photons(s.light.to_numpy(), s.t.to_numpy(), k)]
                        Xtr = np.concatenate([X(tr, k, tr[k].to_numpy()) for k in ks])
                        ytr = np.concatenate([((tr[k] > 0) == tr.gold).to_numpy() for k in ks])
                        lr = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
                        conf = lambda s, k, m, lr=lr: lr.predict_proba(X(s, k, m))[:, 1]
                    m, k, passes = run_policy(te, conf, thr)
                    res.append(pd.DataFrame(dict(m=m, gold=te.gold.to_numpy(),
                                                 lat=te.t.to_numpy() * k + passes * a.vlm_ms)))
                r = pd.concat(res)
                out.append(dict(method=f"policy-{kind}", setting=f"t={t_mode},thr={thr}",
                                **metrics(r.m.to_numpy(), r.gold.to_numpy()), lat=r.lat.mean()))

    res = pd.DataFrame(out)
    p = REPO_ROOT / "results" / "journal" / f"policy_{a.set}_{a.model}_{a.dir}_vlm{a.vlm_ms:g}.csv"
    res.to_csv(p, index=False)

    # Pareto summary: best accuracy per method within latency budgets
    pd.set_option("display.width", 200)
    print(f"\nVLM pass = {a.vlm_ms} ms. Best accuracy (AUROC) per method within mean-latency budget:")
    tab = {}
    for B in (70, 100, 130, 200, 330):
        tab[B] = {}
        for meth, g in res.groupby("method"):
            g = g[g.lat <= B]
            if len(g):
                r = g.loc[g.acc.idxmax()]
                tab[B][meth] = f"{r.acc:.3f} ({r.auroc:.3f}) @{r.lat:.0f}"
    print(pd.DataFrame(tab).fillna("-").to_string())

    # is the model confidently wrong in the dark? selective-prediction AUROC of |m| for correctness
    print("\nSelective prediction (AUROC of confidence for correctness), single 33 ms frame:")
    s1 = cap[(cap.n == 1) & (cap.t == 33.3)]
    for L, g in s1.groupby("light"):
        corr = ((g.m > 0) == g.gold).to_numpy()
        print(f"  light {L}: acc {corr.mean():.3f}, |m| AUROC {P.auroc(np.abs(g.m.to_numpy()), corr):.3f}, "
              f"yes-ratio {(g.m > 0).mean():.3f}")
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
