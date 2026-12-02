"""Checks asked for in the review of the point-defect report (docs/REVIEW_RESPONSE.md).

    python scripts/pilots/review_checks.py glass-auc --out results/review_checks_<date>
        A5. The finder's glass-level score (the highest "not intact" probability of any atom,
        calibrated and raw) for every real test defect and every defect-free test glass,
        saved per glass, and the area under the ROC curve per defect type next to the pooled
        value of the report (0.752). Vacancy and interstitial glasses have 255 and 257 atoms,
        so counting atoms separates them from the 256-atom defect-free glasses perfectly;
        Frenkel and antisite glasses have 256. A few minutes on a CPU.

    python scripts/pilots/review_checks.py tolerance --out results/review_checks_<date> \\
        --max-examples 50
        A2. The repair test minimises with PyTorch FIRE until the largest force is below
        1e-6, while the dataset was minimised with LAMMPS to 1e-8, and "restored" means every
        atom within 0.05 sigma of the original. This reruns the restored test of the finder
        and of the classical measures on the first max-examples real test defects of each
        type, once at 1e-6 and once at 1e-8, with everything else the same, and counts the
        defects whose verdict changes. Also records whether every run reached 1e-8. About
        30-60 minutes for 50 per type on 4 cores; --max-examples 200 runs all 750 defects.

Writes <out>/glass_auc.json and glass_scores.csv, or <out>/tolerance.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

from glassdiff.data.point_defects import AtomRole, load_point_defects, real_defects
from glassdiff.physics.fire import fire_minimize_many
from glassdiff.physics.ka_potential import ka_energy
from glassdiff.types import Structures

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/ka2d_256_point_defects"
FINDER = ROOT / "results/kaggle_pd_20261110-1042Z/training/pd_detect_v2/ema.pt"
KINDS = ("vacancy", "interstitial", "frenkel", "antisite")

_spec = importlib.util.spec_from_file_location("baseline_routes", ROOT / "scripts/pilots/baseline_routes.py")  # fmt: skip
br = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(br)
ev = br.ev  # the evaluation module the baseline routes use: one copy, patched once


def load(n: int) -> dict:
    """The first n test examples of each kind, real defects only (as the report's evaluation)."""
    data = load_point_defects(DATA / "test.npz")
    return real_defects({k: d.subset(slice(0, n)) for k, d in data.items()})


def finder_models(threads: int = 4):
    log_prior = ev.finder_log_prior(str(FINDER), DATA)[0]
    return ev.Models(str(FINDER), str(FINDER), threads=threads, device="cpu", log_prior=log_prior,
                     do_heal=False)  # fmt: skip


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Area under the ROC curve: the chance that a defected glass scores above a defect-free one."""
    s = np.concatenate([pos, neg])
    ranks = s.argsort().argsort() + 1.0  # as eval_point_defects.glass_level
    n1, n0 = len(pos), len(neg)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def glass_auc(out: Path, n: int = 200, boot: int = 10_000, seed: int = 0) -> dict:
    data = load(n)
    models = finder_models()
    clean = next(iter(data.values()))
    _, first = np.unique(clean.glass.numpy(), return_index=True)
    clean = clean.subset(torch.from_numpy(first))  # the defect-free test glasses
    prior = models.log_prior
    scores: dict[str, dict] = {}
    for label, lp in (("calibrated", prior), ("raw", None)):
        models.log_prior = lp

        def top(pos, types, box):
            p = models.role_prob(pos.numpy(), types.numpy(), box.numpy())
            return (1 - p[..., int(AtomRole.INTACT)]).max(-1)

        scores[label] = {"defect-free": top(clean.orig_pos, clean.orig_types, clean.box)}
        for k, d in data.items():
            scores[label][k] = top(d.pos, d.types, d.box)
    models.log_prior = prior
    glasses = {"defect-free": clean.glass.numpy(), **{k: d.glass.numpy() for k, d in data.items()}}
    atoms = {"defect-free": np.full(len(clean), clean.orig_pos.shape[1]),
             **{k: np.full(len(d), d.pos.shape[1]) for k, d in data.items()}}  # fmt: skip
    rng = np.random.default_rng(seed)
    ids = np.unique(glasses["defect-free"])
    res: dict = {"data": "data/ka2d_256_point_defects/test.npz (real defects, first 200 per type)",
                 "defect_free_glasses": len(clean), "per_type": {}, "bootstrap": boot}  # fmt: skip
    for label in ("calibrated", "raw"):
        s = scores[label]
        res[label] = {
            "pooled": round(auc(np.concatenate([s[k] for k in KINDS]), s["defect-free"]), 3)
        }
        by_glass = {
            key: {g: s[key][glasses[key] == g] for g in ids} for key in ("defect-free", *KINDS)
        }
        for k in KINDS:
            draws = []
            for _ in range(boot):  # resample test glasses, as every interval of the report
                pick = rng.choice(ids, len(ids))
                pos = np.concatenate([by_glass[k][g] for g in pick])
                neg = np.concatenate([by_glass["defect-free"][g] for g in pick])
                draws.append(auc(pos, neg))
            res[label][k] = dict(auc=round(auc(s[k], s["defect-free"]), 3),
                                 ci95=[round(float(np.percentile(draws, q)), 3) for q in (2.5, 97.5)],
                                 defected_glasses=int(len(s[k])))  # fmt: skip
    # counting atoms alone: perfect for vacancies and interstitials, chance for the others
    res["atom_count_only"] = {k: (1.0 if atoms[k][0] != 256 else 0.5) for k in KINDS}
    res["atoms_per_glass"] = {k: int(v[0]) for k, v in atoms.items()}
    lines = ["set,glass,atoms,score_calibrated,score_raw"]
    for k in ("defect-free", *KINDS):
        for g, a, c, r in zip(glasses[k], atoms[k], scores["calibrated"][k], scores["raw"][k]):
            lines.append(f"{k},{int(g)},{int(a)},{c:.6f},{r:.6f}")
    (out / "glass_scores.csv").write_text("\n".join(lines) + "\n")
    (out / "glass_auc.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({lab: res[lab] for lab in ("calibrated", "raw")}, indent=1))
    return res


def tolerance(out: Path, n: int, workers: int) -> dict:
    data = load(n)
    models = finder_models()
    models.energy_search_flags = {"energy"}  # as the report's test evaluation
    # reference statistics from the whole test split, exactly as the report's evaluation
    # (scripts/eval_point_defects.py for the energy, scripts/pilots/baseline_routes.py for the
    # cell area and the unlike neighbours), not from the subset checked here
    full = load_point_defects(DATA / "test.npz")
    first_kind = next(iter(full.values()))
    e = ka_energy(Structures(first_kind.orig_pos, first_kind.orig_types, first_kind.box), per_atom=True)  # fmt: skip
    t = first_kind.orig_types
    mu = np.array([float(e[t == s].mean()) for s in (0, 1)])
    sd = np.array([float(e[t == s].std()) for s in (0, 1)])
    _, first = np.unique(first_kind.glass.numpy(), return_index=True)
    r = first_kind.subset(torch.from_numpy(first))
    rp, rt, rb = r.orig_pos.numpy(), r.orig_types.numpy(), r.box.numpy()
    stats = {
        "geometry": br.species_stats(np.stack([br.voronoi_area(p, b) for p, b in zip(rp, rb)]), rt),
        "bonds": br.species_stats(np.stack([br.unlike_neighbours(p, q, b) for p, q, b in zip(rp, rt, rb)]), rt),
    }  # fmt: skip
    res: dict = {"examples_per_type": {k: len(d) for k, d in data.items()}, "runs": {}}
    for fmax in (1e-6, 1e-8):
        forces: list[float] = []

        def minimise(jobs, workers=None, _fmax=fmax, **kw):
            result = fire_minimize_many(jobs, workers=workers, fmax=_fmax, **kw)
            forces.extend(f for _, f in result)
            return result

        ev.fire_minimize_many = minimise  # every repair route of the finder and the measures
        t0 = time.time()
        run: dict = {}
        for i, k in enumerate(KINDS):
            d = data[k]
            fin = ev.evaluate_kind(d, models, mu, sd, np.random.default_rng([0, i]), workers)
            run[k] = {f"finder: {route}": v for route, v in fin["each"]["restored"].items()}
            pos, types, box = d.pos.numpy(), d.types.numpy(), d.box.numpy()
            za = br.area_z(pos, types, box, *stats["geometry"])
            zu = br.bonds_z(pos, types, box, *stats["bonds"])
            ze = ev.energy_z(pos, types, box, mu, sd)
            b = br.evaluate(d, k, za, zu, ze, workers, methods=("geometry", "bonds", "energy"))
            for m in ("geometry", "bonds", "energy"):
                if "restored_each" in b[m]:
                    run[k][f"{m}: restored"] = b[m]["restored_each"]
        forces_arr = np.array(forces)
        res["runs"][f"{fmax:g}"] = dict(
            restored=run, seconds=round(time.time() - t0), minimisations=int(len(forces_arr)),
            reached=int((forces_arr < fmax).sum()), largest_final_force=float(forces_arr.max()),
        )  # fmt: skip
        print(f"fmax {fmax:g}: {len(forces_arr)} minimisations, {int((forces_arr < fmax).sum())} reached it, {time.time() - t0:.0f}s", flush=True)  # fmt: skip
    ev.fire_minimize_many = fire_minimize_many
    a, b = res["runs"]["1e-06"]["restored"], res["runs"]["1e-08"]["restored"]
    res["changed"] = {}
    for k in KINDS:
        for route in a[k]:
            x, y = np.array(a[k][route]), np.array(b[k][route])
            res["changed"][f"{k} | {route}"] = dict(
                rate_1e6=round(float(x.mean()), 4), rate_1e8=round(float(y.mean()), 4),
                changed=int((x != y).sum()), of=int(len(x)),
            )  # fmt: skip
    res["total_changed"] = int(sum(v["changed"] for v in res["changed"].values()))
    res["total_verdicts"] = int(sum(v["of"] for v in res["changed"].values()))
    (out / "tolerance.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"verdicts changed: {res['total_changed']} of {res['total_verdicts']}")
    for key, v in res["changed"].items():
        print(
            f"  {key}: {v['rate_1e6']:.3f} -> {v['rate_1e8']:.3f}, changed {v['changed']}/{v['of']}"
        )
    return res


def receptive_field(out: Path) -> dict:
    """How much of a glass each atom's label can depend on, after 1-4 message-passing layers.

    Messages travel atom to atom along the neighbour graph (r < r_c), not through empty space,
    so the reach of L layers is the fraction of atoms within L hops, not the area of a disc of
    radius L*r_c. Measured on the test glasses, which all have 256 atoms in the same box.
    """
    import numpy as np

    d = np.load(ROOT / "data/ka2d_256_point_defects/test.npz")
    pos = d["antisite_pos"]  # 256 atoms, the defect does not change the count
    n_atoms = pos.shape[1]
    box = float(np.sqrt(n_atoms / 1.2))
    rc, layers = 2.5, 4
    cov: dict[int, list[float]] = {k: [] for k in range(1, layers + 1)}
    for g in pos:
        r = g[None] - g[:, None]
        r -= box * np.round(r / box)
        adj = (np.linalg.norm(r, axis=-1) < rc) & ~np.eye(n_atoms, dtype=bool)
        reach = np.eye(n_atoms, dtype=bool)
        for k in range(1, layers + 1):
            reach = reach | (reach @ adj)
            cov[k].append(float(reach.sum(1).mean() / n_atoms))
    res = {
        "glasses": len(pos),
        "atoms": n_atoms,
        "box": round(box, 3),
        "cutoff": rc,
        "reached": {str(k): round(float(np.mean(v)), 4) for k, v in cov.items()},
    }
    (out / "receptive_field.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["glass-auc", "tolerance", "receptive-field"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-examples", type=int, default=50, help="tolerance: per defect type")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.what == "glass-auc":
        glass_auc(args.out)
    elif args.what == "receptive-field":
        receptive_field(args.out)
    else:
        tolerance(args.out, args.max_examples, args.workers)


if __name__ == "__main__":
    main()
