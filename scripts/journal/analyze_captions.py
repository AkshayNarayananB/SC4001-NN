"""CHAIR scores of the captions generated under each capture setting (run_capture.py --caption).

    python -m scripts.journal.analyze_captions --annotations /mnt/Data/akshay/coco/annotations

Per (model, light, speed, setting): CHAIR_s (captions with a hallucinated object), CHAIR_i (hallucinated share of
mentioned objects), recall (share of true objects mentioned), objects mentioned per caption.
Writes results/journal/chair_captures.csv.
"""
import argparse
import json

import pandas as pd

from scripts.journal import protocol as P
from scripts.journal.analyze_policy import PAT
from src.chair import Chair
from src.paths import REPO_ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--models", nargs="+", default=["llava-1.5-7b", "qwen2.5-vl-7b", "qwen2.5-vl-3b"])
    a = ap.parse_args()
    ev = Chair(a.annotations)
    recs = []
    for model in a.models:
        d = P.JOURNAL_ROOT / "pope_fresh" / model / "caption_capsel_lim200"
        df = pd.DataFrame([json.loads(l) for f in sorted(d.glob("shard*/rows.jsonl")) for l in open(f)])
        df["id"] = df.image.str.extract(r"(\d+)\.jpg")[0].astype(int)
        assert df.id.isin(ev.gt).mean() > 0.95
        for cond, g in df.groupby("cond"):
            s = ev.score(dict(zip(g.id, g.caption)))
            r = PAT.match(cond).groupdict()
            recs.append(dict(model=model, light=float(r["light"]), speed=float(r["speed"]),
                             setting=f"{r['t']}x{r['n']}", capture_ms=float(r["t"]) * int(r["n"]),
                             chair_s=s["chair_s"], chair_i=s["chair_i"], recall=s["recall"],
                             objects=sum(len(v["mentioned"]) for v in s["per_image"].values()) / len(g)))
    out = pd.DataFrame(recs)
    out.to_csv(REPO_ROOT / "results" / "journal" / "chair_captures.csv", index=False)
    pd.set_option("display.width", 220)
    print("Mean over speeds, by light and setting")
    print(out.pivot_table(index=["model", "light"], columns="setting", values=["chair_i", "recall"]).round(3).to_string())
    print("\nMean over lights, by speed and setting")
    print(out.pivot_table(index=["model", "speed"], columns="setting", values=["chair_i", "recall"]).round(3).to_string())


if __name__ == "__main__":
    main()
