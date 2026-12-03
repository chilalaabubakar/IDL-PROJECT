"""Model selection for the finder: every trained candidate scored on validation and test.

    python scripts/pilots/finder_selection.py --out results/finder_selection_<date>

Candidates (all saved in results/):
    EGNN from the denoiser, 60,000 updates (the finder of the report) and 20,000 updates;
    EGNN from random weights, transformer and CNN, 20,000 updates, three seeds each;
    the six ablation settings after 2,000 updates, three seeds each (final weights).
Each flags one atom per real defect with its calibrated probability of the matching role
(scripts/eval_point_defects.py); a defect is found when that atom is within 1.5 sigma of it.
The best model is the one that finds the most validation defects over all four types; test
numbers are reported next to it, never used to choose. About an hour on 4 CPU cores.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("eval_pd", ROOT / "scripts/eval_point_defects.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

DATA = ROOT / "data/ka2d_256_point_defects"
KINDS = ("vacancy", "interstitial", "frenkel", "antisite")
ABLATIONS = ("reference", "scratch", "layers2", "layers1", "no_weights", "real_only")


def candidates() -> list[dict]:
    out = [
        dict(name="EGNN, from denoiser, 60k", family="EGNN from denoiser, 60,000 updates", seed=0,
             path=ROOT / "results/kaggle_pd_20261110-1042Z/training/pd_detect_v2/ema.pt"),
        dict(name="EGNN, from denoiser, 20k", family="EGNN from denoiser, 20,000 updates", seed=0,
             path=ROOT / "results/kaggle_pd_20261107-2024Z/training/pd_detect/ema.pt"),
    ]  # fmt: skip
    families = {"egnn_scratch": "EGNN from random weights, 20,000 updates",
                "attention": "Transformer, 20,000 updates", "cnn": "CNN, 20,000 updates"}  # fmt: skip
    for key, family in families.items():
        for seed in range(3):
            path = sorted(ROOT.glob(f"results/kaggle_arch_*/training/{key}_s{seed}/ema.pt"))
            if path:
                out.append(dict(name=f"{key} s{seed}", family=family, seed=seed, path=path[-1]))
    for setting in ABLATIONS:
        for seed in range(3):
            path = (ROOT / f"results/point_defects_ablations_20261112/{setting}.pt" if seed == 0
                    else ROOT / f"results/point_defects_seeds_20261114/{setting}_s{seed}.pt")  # fmt: skip
            if path.exists():
                out.append(dict(name=f"ablation {setting} s{seed}",
                                family=f"Ablation: {setting}, 2,000 updates", seed=seed, path=path))  # fmt: skip
    return out


def score(path: Path, data: dict, threads: int) -> dict:
    log_prior = ev.finder_log_prior(str(path), DATA)[0]
    models = ev.Models(str(path), str(path), threads=threads, device="cpu", log_prior=log_prior,
                       do_heal=False)  # fmt: skip
    found = {}
    for kind, d in data.items():
        pos, types, box, sites = d.pos.numpy(), d.types.numpy(), d.box.numpy(), d.sites.numpy()
        p = models.role_prob(pos, types, box)[..., int(ev.REPAIR_ROLE[d.kind])]
        top = pos[np.arange(len(pos)), p.argmax(-1)]
        dist = np.stack([np.linalg.norm(ev.wrap(top - sites[:, k], box), axis=-1) for k in range(2)]).min(0)  # fmt: skip
        found[kind] = (dist < ev.HIT_RADIUS).astype(int)
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    splits = {s: ev.real_defects(ev.load_point_defects(str(DATA / f"{s}.npz"))) for s in ("val", "test")}  # fmt: skip
    res: dict = {"models": {}, "defects": {s: {k: len(d) for k, d in v.items()} for s, v in splits.items()}}  # fmt: skip
    t0 = time.time()
    for c in candidates():
        entry = dict(family=c["family"], seed=c["seed"], path=str(c["path"].relative_to(ROOT)))
        for split, data in splits.items():
            f = score(c["path"], data, args.threads)
            entry[split] = {k: round(float(v.mean()), 4) for k, v in f.items()}
            entry[split]["all"] = round(float(np.concatenate(list(f.values())).mean()), 4)
            entry[f"{split}_each"] = {k: v.tolist() for k, v in f.items()}
        res["models"][c["name"]] = entry
        print(f"{c['name']:32s} val {entry['val']['all']:.3f}  test {entry['test']['all']:.3f}  ({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
        (args.out / "selection.json").write_text(json.dumps(res, indent=1) + "\n")
    # families: mean and spread over seeds
    fam: dict = {}
    for name, e in res["models"].items():
        fam.setdefault(e["family"], []).append(e)
    res["families"] = {}
    for family, es in fam.items():
        row = {}
        for split in ("val", "test"):
            for k in (*KINDS, "all"):
                v = np.array([e[split][k] for e in es])
                row[f"{split}_{k}"] = round(float(v.mean()), 4)
            v = np.array([e[split]["all"] for e in es])
            row[f"{split}_all_sd"] = round(float(v.std(ddof=1)), 4) if len(v) > 1 else None
        row["runs"] = len(es)
        res["families"][family] = row
    best = max(res["models"], key=lambda n: res["models"][n]["val"]["all"])
    best_family = max(res["families"], key=lambda f: res["families"][f]["val_all"])
    res["best_model_by_validation"] = best
    res["best_family_by_validation"] = best_family
    res["seconds"] = round(time.time() - t0)
    (args.out / "selection.json").write_text(json.dumps(res, indent=1) + "\n")
    lines = ["# Finder selection on the validation defects", "",
             "Found (%) on real defects, calibrated; mean over runs (seeds). Chosen on validation only.",
             "", "| Candidate | Runs | Val vac | Val int | Val displ | Val anti | **Val all** | Test all |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for family, r in sorted(res["families"].items(), key=lambda kv: -kv[1]["val_all"]):
        sd = f" ± {100 * r['val_all_sd']:.1f}" if r["val_all_sd"] is not None else ""
        lines.append(f"| {family} | {r['runs']} | {100 * r['val_vacancy']:.1f} | {100 * r['val_interstitial']:.1f} | "
                     f"{100 * r['val_frenkel']:.1f} | {100 * r['val_antisite']:.1f} | {100 * r['val_all']:.1f}{sd} | {100 * r['test_all']:.1f} |")  # fmt: skip
    lines += ["", f"Best single model on validation: {best}; best family: {best_family}."]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
