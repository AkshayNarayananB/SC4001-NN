"""Stage 1 of the real-data labels: OWLv2 scores for the 80 COCO classes on each scene's CLEAN reference (CPU).

    HF_HOME=... HF_HUB_OFFLINE=1 python -m scripts.journal.real.label_owl --root /mnt/Data/akshay/real --source hdrplus

Reference = HDR+ merged result (final.jpg) or SID long exposure (same RAW pipeline as the test frames).
Writes <root>/labels/refs/<source>/<scene>.jpg and <root>/labels/owl_<source>.jsonl (scene, scores{class: max score}).
Resumable: scenes already in the jsonl are skipped. Stage 2 asks Qwen-7B; only classes on which both agree are kept.
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from src import real_raw as R

LONG_SIDE = 1280


def references(root, source):
    if source == "hdrplus":
        return {p.parent.name: p for p in sorted((root / "hdrplus" / "results_20171023").glob("*/final.jpg"))}
    return {p.stem: p for p in sorted((root / "sid" / "extracted" / "Sony" / "long").glob("*.ARW"))}


def load_reference(path):
    if path.suffix == ".ARW":
        lin = R.downsample(R.decode(path), LONG_SIDE)
        return R.isp(lin, R.ae_gain(lin), LONG_SIDE)
    im = Image.open(path).convert("RGB")
    im.thumbnail((LONG_SIDE, LONG_SIDE), Image.LANCZOS)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--source", choices=("hdrplus", "sid"), required=True)
    ap.add_argument("--annotations", type=Path, default=Path("/mnt/Data/akshay/coco/annotations"))
    ap.add_argument("--threads", type=int, default=10)
    a = ap.parse_args()
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    torch.set_num_threads(a.threads)
    repo = "google/owlv2-base-patch16-ensemble"
    proc, model = Owlv2Processor.from_pretrained(repo), Owlv2ForObjectDetection.from_pretrained(repo).eval()
    classes = [c["name"] for c in json.loads((a.annotations / "instances_val2014.json").read_text())["categories"]]
    assert len(classes) == 80
    refs = references(a.root, a.source)
    out = a.root / "labels"
    (out / "refs" / a.source).mkdir(parents=True, exist_ok=True)
    jl = out / f"owl_{a.source}.jsonl"
    done = {json.loads(l)["scene"] for l in open(jl)} if jl.exists() else set()
    with open(jl, "a") as f:
        for scene, path in tqdm([(s, p) for s, p in refs.items() if s not in done], mininterval=60):
            im = load_reference(path)
            im.save(out / "refs" / a.source / f"{scene}.jpg", quality=95)
            enc = proc(text=[[f"a photo of a {c}" for c in classes]], images=im, return_tensors="pt")
            with torch.inference_mode():
                s = model(**enc).logits[0].sigmoid().max(0).values
            f.write(json.dumps(dict(scene=scene, scores={c: round(float(v), 4) for c, v in zip(classes, s)})) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
