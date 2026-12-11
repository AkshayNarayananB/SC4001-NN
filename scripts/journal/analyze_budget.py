"""Sensing vs compute at equal latency: every choice is made on DEV (pope), every number reported on TEST (pope_fresh).

    python -m scripts.journal.analyze_budget --model llava-1.5-7b [--vlm-ms 60]

Latency of an answer = frames x exposure + model passes x VLM_MS (+ DAE_MS per restoration).
Option families: capture (exposure x burst, 1 pass), dae / vcd / mv (compute fixes on a single shot), joint (all of them).
Selection on DEV under a latency budget, by AUROC averaged over the 16 (light, speed) scenes:
  fixed   one option for every scene
  scene   one option per scene (needs an exposure meter and an IMU)
  video   fixed option with exposure <= 33 ms (a camera that keeps its video settings and only adds compute)
Metrics are averaged over scenes: AUROC, and balanced accuracy at threshold 0. Intervals: image-clustered bootstrap.
"""
import argparse
import json

import numpy as np
import pandas as pd

from scripts.journal import protocol as P
from scripts.journal.analyze_policy import PAT
from src.paths import REPO_ROOT

CACHE = P.JOURNAL_ROOT / "cache"
DIRS = {"pope": "capture_full", "pope_fresh": "capture_full_lim500"}
BUDGETS = (70, 100, 130, 200, 330)
MV = ("blur1", "blur2", "blur3", "hflip", "dae")


def load_matrix(pope_set, model):
    """dict(S [questions, conditions, (yes, no, top)], conds, image, text, gold) over the finished shards, cached."""
    d = P.JOURNAL_ROOT / pope_set / model / DIRS[pope_set]
    shards = sorted(f.parent for f in d.glob("shard*/DONE"))
    p = CACHE / f"{pope_set}_{model}_{len(shards)}.npz"
    if not p.exists():
        cols = {}
        rows = {}
        vals = []
        for s in shards:
            for line in open(s / "rows.jsonl"):
                r = json.loads(line)
                i = rows.setdefault((r["image"], r["text"]), len(rows))
                vals.append((i, cols.setdefault(r["cond"], len(cols)), r["yes"], r["no"], r["top"]))
        v = np.array(vals)
        S = np.full((len(rows), len(cols), 3), np.nan, np.float32)
        S[v[:, 0].astype(int), v[:, 1].astype(int)] = v[:, 2:]
        assert not np.isnan(S).any()
        gold = {(q["image"], q["text"]): q["label"] == "yes" for s in P.SPLITS for q in P.questions(pope_set, s)}
        CACHE.mkdir(exist_ok=True)
        np.savez(p, S=S, conds=list(cols), image=[k[0] for k in rows], text=[k[1] for k in rows],
                 gold=[gold[k] for k in rows])
    z = np.load(p)
    return {k: z[k] for k in z.files}


def vcd_score(real, neg, alpha=1.0, beta=0.1):
    m = real[:, 0] - real[:, 1]
    z = (1 + alpha) * m - alpha * (neg[:, 0] - neg[:, 1])
    cut = np.log(beta) + real[:, 2]
    z = np.where(real[:, 1] < cut, np.inf, z)
    z = np.where(real[:, 0] < cut, -np.inf, z)
    return P.decision_score(z, m)


def build_options(D, vlm_ms, dae_ms):
    """{(light, speed): {(family, t, n, fusion): (latency, score)}}"""
    ix = {c: i for i, c in enumerate(D["conds"])}
    S = D["S"].astype(float)
    M = S[..., 0] - S[..., 1]
    out = {}
    for c, i in ix.items():
        r = PAT.match(c).groupdict()
        if r["x"]:
            continue
        t, n = float(r["t"]), int(r["n"])
        if r["fusion"] == "naive" and float(r["speed"]) > 0:
            continue
        o = out.setdefault((float(r["light"]), float(r["speed"])), {})
        o[("capture", t, n)] = (t * n + vlm_ms, M[:, i])
        if n == 1:
            o[("dae", t, 1)] = (t + vlm_ms + dae_ms, M[:, ix[f"{c}__dae"]])
            o[("vcd", t, 1)] = (t + 2 * vlm_ms, vcd_score(S[:, i], S[:, ix[f"{c}__vcdneg"]]))
            if all(f"{c}__{v}" in ix for v in MV):
                o[("mv", t, 1)] = (t + 6 * vlm_ms + dae_ms, M[:, [i] + [ix[f"{c}__{v}"] for v in MV]].mean(1))
    return out


def bacc(m, g):
    return ((m > 0)[g].mean() + (m <= 0)[~g].mean()) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llava-1.5-7b")
    ap.add_argument("--vlm-ms", type=float, default=60.0)
    ap.add_argument("--dae-ms", type=float, default=10.0)
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    dev, test = load_matrix("pope", a.model), load_matrix("pope_fresh", a.model)
    Od, Ot = (build_options(D, a.vlm_ms, a.dae_ms) for D in (dev, test))
    scenes = sorted(Od)
    keys = list(Od[scenes[0]])
    A = pd.DataFrame({s: {k: P.auroc(Od[s][k][1], dev["gold"]) for k in keys} for s in scenes})
    lat = {k: Od[scenes[0]][k][0] for k in keys}
    fams = {"capture": ("capture",), "dae": ("dae",), "vcd": ("vcd",), "mv": ("mv",),
            "compute": ("dae", "vcd", "mv"), "joint": ("capture", "dae", "vcd", "mv")}
    print(f"{a.model}: DEV {len(set(dev['image']))} images, TEST {len(set(test['image']))} images, "
          f"{len(test['gold'])} TEST questions, yes-rate {test['gold'].mean():.2f}")

    def choose(fam, mode, B):
        ok = [k for k in keys if k[0] in fams[fam] and lat[k] <= B and (mode != "video" or k[1] <= 33.5)]
        if not ok:
            return None
        sub = A.loc[ok]
        best = sub.mean(axis=1).idxmax()
        return {s: (sub[s].idxmax() if mode == "scene" else best) for s in scenes}

    recs, picks = [], {}
    g = test["gold"]
    for B in BUDGETS:
        for fam in fams:
            for mode in ("video", "fixed", "scene"):
                ch = choose(fam, mode, B)
                if ch is None:
                    continue
                sc = [Ot[s][ch[s]][1] for s in scenes]
                picks[(B, fam, mode)] = sc
                recs.append(dict(budget=B, family=fam, mode=mode, auroc=np.mean([P.auroc(m, g) for m in sc]),
                                 bacc=np.mean([bacc(m, g) for m in sc]), worst=min(P.auroc(m, g) for m in sc),
                                 latency=np.mean([lat[ch[s]] for s in scenes]),
                                 choice=str(ch[scenes[0]]) if mode != "scene" else
                                 "; ".join(f"{s}:{ch[s][0]} {ch[s][1]:g}x{ch[s][2]}" for s in scenes)))
    res = pd.DataFrame(recs)
    out = REPO_ROOT / "results" / "journal" / f"budget_{a.model}_vlm{a.vlm_ms:g}.csv"
    res.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    for col in ("auroc", "bacc"):
        print(f"\nTEST {col}, mean over 16 scenes")
        print(res.pivot_table(index=["family", "mode"], columns="budget", values=col).round(3).to_string())
    print("\nFixed choices:\n", res[(res["mode"] == "fixed")].pivot(index="family", columns="budget", values="choice").to_string())

    contrasts = [(("capture", "fixed"), ("compute", "video")), (("capture", "scene"), ("capture", "fixed")),
                 (("joint", "scene"), ("capture", "scene")), (("joint", "scene"), ("joint", "fixed"))]
    boots = list(P.cluster_boot(test["image"], a.boot, np.random.default_rng(0)))
    cr = []
    print("\nTEST AUROC differences [95% CI]")
    for x, y in contrasts:
        for B in BUDGETS:
            if (B, *x) not in picks or (B, *y) not in picks:
                continue
            X, Y = picks[(B, *x)], picks[(B, *y)]
            f = lambda i: np.mean([P.auroc(p[i], g[i]) - P.auroc(q[i], g[i]) for p, q in zip(X, Y) if p is not q])\
                * np.mean([p is not q for p, q in zip(X, Y)]) if any(p is not q for p, q in zip(X, Y)) else 0.0
            d = f(np.arange(len(g)))
            lo, hi = np.percentile([f(i) for i in boots], [2.5, 97.5])
            cr.append(dict(a="-".join(x), b="-".join(y), budget=B, d=d, lo=lo, hi=hi))
            print(f"  B{B}: {'-'.join(x)} vs {'-'.join(y)}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]", flush=True)
    pd.DataFrame(cr).to_csv(str(out).replace(".csv", "_ci.csv"), index=False)


if __name__ == "__main__":
    main()
