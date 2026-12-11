"""Optimistic test of a per-image capture controller: can image content improve on choosing the capture per scene?

    python -m scripts.journal.analyze_controller --model llava-1.5-7b

For each option (exposure x burst within the budget) a regressor predicts the per-image log loss of the calibrated
answer, from (light, speed) alone or from (light, speed) + statistics of the CLEAN image. A real controller only sees
noisy frames, so the second one is an upper bound for this feature set. Fit on DEV, scored once on TEST.
`half` picks per image from the labelled loss on half of its questions and is scored on the other half: whether the
best setting is a stable property of an image at all (shrinkage tuned on DEV).
"""
import argparse

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from scripts.journal import protocol as P
from scripts.journal.analyze_budget import build_options, load_matrix
from src.degradations import srgb_to_linear
from src.paths import DATA_ROOT, REPO_ROOT


def image_stats(path):
    x = srgb_to_linear(np.asarray(Image.open(path).convert("RGB"), np.float64) / 255).mean(-1)
    f = [x.mean(), np.median(x), x.std(), (x < 0.05).mean()]
    for _ in range(3):
        gy, gx = np.abs(np.diff(x, axis=0)).mean(), np.abs(np.diff(x, axis=1)).mean()
        f += [np.log(gy + 1e-5), np.log(gx + 1e-5)]
        h, w = x.shape[0] // 2 * 2, x.shape[1] // 2 * 2
        x = x[:h, :w].reshape(h // 2, 2, w // 2, 2).mean((1, 3))
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llava-1.5-7b")
    ap.add_argument("--vlm-ms", type=float, default=60.0)
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    data = {s: load_matrix(s, a.model) for s in ("pope", "pope_fresh")}
    opts = {s: build_options(D, a.vlm_ms, 10.0) for s, D in data.items()}
    scenes = sorted(opts["pope"])
    info = {}
    for s, D in data.items():
        u, inv = np.unique(D["image"], return_inverse=True)
        src = next(p for p in (DATA_ROOT / s / "coco_val2014", DATA_ROOT / s / "images" / "clean") if p.exists())
        info[s] = (u, inv, np.array([image_stats(next(src.glob(n.rsplit(".", 1)[0] + ".*"))) for n in u]))
    recs = []
    for B in (130, 200, 330):
        keys = [k for k, v in opts["pope"][scenes[0]].items() if k[0] == "capture" and v[0] <= B]
        # calibrated logit + log loss per (scene, option); calibration fitted on DEV only
        Z = {s: np.empty((len(scenes), len(keys), len(D["gold"]))) for s, D in data.items()}
        for i, sc in enumerate(scenes):
            for j, k in enumerate(keys):
                lr = LogisticRegression(C=100).fit(opts["pope"][sc][k][1][:, None], data["pope"]["gold"])
                for s in data:
                    Z[s][i, j] = lr.decision_function(opts[s][sc][k][1][:, None])
        loss = {s: np.logaddexp(0, np.where(data[s]["gold"], -Z[s], Z[s])) for s in data}

        def per_image(s, mask=None):
            u, inv, _ = info[s]
            w = np.ones(len(inv)) if mask is None else mask.astype(float)
            n = np.bincount(inv, w, len(u))
            L = np.stack([[np.bincount(inv, loss[s][i, j] * w, len(u)) for j in range(len(keys))]
                          for i in range(len(scenes))])
            return L / np.maximum(n, 1)                         # scenes x options x images

        Ld = per_image("pope")
        scene_pick = Ld.mean(-1).argmin(1)                      # scenes
        X = {}
        for s in data:
            F = info[s][2]
            X[s] = np.concatenate([np.c_[np.tile(sc, (len(F), 1)), F] for sc in scenes])
        picks = {"scene": np.repeat(scene_pick[:, None], len(info["pope_fresh"][0]), 1)}
        for name, cols in (("ctrl-sensors", slice(0, 2)), ("ctrl-image", slice(None))):
            rel = Ld - Ld.mean(1, keepdims=True)                # only differences between options matter
            pred = np.stack([HistGradientBoostingRegressor(max_iter=80, learning_rate=0.05, max_leaf_nodes=8,
                                                           min_samples_leaf=100, random_state=0)
                             .fit(X["pope"][:, cols], rel[:, j].ravel()).predict(X["pope_fresh"][:, cols])
                             for j in range(len(keys))], 1)
            picks[name] = pred.argmin(1).reshape(len(scenes), -1)

        # split-half: is the best setting a stable property of the image?
        def half(s, w):
            rng = np.random.default_rng(0)
            mask = rng.random(len(data[s]["gold"])) < 0.5
            prior = Ld.mean(-1)[:, :, None]
            L = per_image(s, mask) - per_image(s, mask).mean((1), keepdims=True)
            pr = prior - prior.mean(1, keepdims=True)
            return mask, (w * L + (1 - w) * pr).argmin(1)
        def heldout(s, pk, q):
            inv = info[s][1]
            return np.mean([loss[s][i, pk[i][inv[q]], q].mean() for i in range(len(scenes))])
        wbest = min((0.0, 0.02, 0.05, 0.1, 0.2, 0.4),
                    key=lambda w: (lambda r: heldout("pope", r[1], np.flatnonzero(~r[0])))(half("pope", w)))
        mask, picks_half = half("pope_fresh", wbest)

        inv, g, imgs = info["pope_fresh"][1], data["pope_fresh"]["gold"], data["pope_fresh"]["image"]
        score = lambda pk: [Z["pope_fresh"][i, pk[i][inv], np.arange(len(g))] for i in range(len(scenes))]
        base = score(picks["scene"])
        boots = list(P.cluster_boot(imgs, a.boot, np.random.default_rng(0)))
        for name, pk in (*picks.items(), ("half", picks_half)):
            q = np.arange(len(g)) if name != "half" else np.flatnonzero(~mask)
            sc = score(pk)
            f = lambda ix: np.mean([P.auroc(x[ix], g[ix]) - P.auroc(y[ix], g[ix]) for x, y in zip(sc, base)])
            keep = np.zeros(len(g), bool)
            keep[q] = True
            lo, hi = np.percentile([f(b[keep[b]]) for b in boots], [2.5, 97.5]) if name != "scene" else (0, 0)
            recs.append(dict(model=a.model, budget=B, method=name, n_options=len(keys),
                             auroc=np.mean([P.auroc(x[q], g[q]) for x in sc]), d_vs_scene=f(q), lo=lo, hi=hi,
                             logloss=heldout("pope_fresh", pk, q), moved=float((pk != picks["scene"]).mean()),
                             w=wbest if name == "half" else np.nan))
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in recs[-1].items()}, flush=True)
    pd.DataFrame(recs).to_csv(REPO_ROOT / "results" / "journal" / f"controller_{a.model}.csv", index=False)


if __name__ == "__main__":
    main()
