"""Check the symmetries of the trained networks on real test glasses.

    python scripts/pilots/equivariance_check.py --out results/finder_errors_<date>/symmetry.json

For 20 defected test glasses (5 per defect type) and each of the 8 symmetries of the square
box (4 quarter turns, 4 mirrors), combined with a random shift and a random renumbering of the
atoms, it measures
    finder:   max |P(gX) - P(X)| over atoms and roles (should be 0: the roles are invariant),
              and whether the flagged atom stays the same;
    denoiser: max |d(gX) - Q d(X)| / max |d(X)| (should be 0: the output turns with the glass).
The networks run in float64 for the check, so the tolerance is round-off, not float32 noise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from glassdiff.data.point_defects import load_point_defects, real_defects
from glassdiff.models.registry import load_denoiser
from glassdiff.types import Structures

ROOT = Path(__file__).resolve().parents[2]
FINDER = ROOT / "results/kaggle_pd_20261110-1042Z/training/pd_detect_v2/ema.pt"
DENOISER = ROOT / "results/kaggle_20261006-0454Z/training/egnn_uncond_smax1/ema.pt"
DATA = ROOT / "data/ka2d_256_point_defects/test.npz"


def d4() -> list[tuple[str, np.ndarray]]:
    out = []
    for k in range(4):
        c, s = np.round(np.cos(k * np.pi / 2)), np.round(np.sin(k * np.pi / 2))
        rot = np.array([[c, -s], [s, c]])
        out.append((f"turn {90 * k}", rot))
        out.append((f"mirror after turn {90 * k}", rot @ np.diag([1.0, -1.0])))
    return out


def check_others(specs: list[str], glasses: list) -> dict:
    """The same test for other finders: largest change of a probability, same flagged atom."""
    out = {}
    for spec in specs:
        name, path = spec.split("=", 1)
        net = load_denoiser(str(ROOT / path), torch.device("cpu")).double().eval()
        rng = np.random.default_rng(1)
        worst, same = 0.0, []
        with torch.no_grad():
            for _, q in d4():
                for pos, types, box in glasses:
                    perm = rng.permutation(len(pos))
                    new = np.mod((pos @ q.T) + rng.uniform(0, box), box)[perm]

                    def probs(p, t, box=box):
                        s = Structures(torch.tensor(p)[None], torch.tensor(t).long()[None], torch.tensor(box)[None])  # fmt: skip
                        return net(s).softmax(-1)[0].numpy()

                    p0, p1 = probs(pos, types), probs(new, types[perm])
                    worst = max(worst, float(np.abs(p1 - p0[perm]).max()))
                    same += [perm[p1[:, c].argmax()] == p0[:, c].argmax() for c in range(1, 5)]
        out[name] = dict(path=path, max_abs_change=worst, same_flagged_atom=float(np.mean(same)))
        print(name, out[name], flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--other", action="append", default=[], metavar="NAME=CKPT",
                    help="another finder to check the same way (e.g. a transformer or CNN)")  # fmt: skip
    ap.add_argument("--other-only", action="store_true", help="keep the EGNN results in --out, add the others")  # fmt: skip
    args = ap.parse_args()
    torch.set_num_threads(4)
    rng = np.random.default_rng(0)
    finder = load_denoiser(str(FINDER), torch.device("cpu")).double().eval()
    denoiser = load_denoiser(str(DENOISER), torch.device("cpu")).double().eval()
    glasses = []
    for d in real_defects(load_point_defects(str(DATA))).values():
        for i in range(5):
            glasses.append((d.pos[i].numpy().astype(np.float64), d.types[i].numpy(), d.box[i].numpy().astype(np.float64)))  # fmt: skip
    if args.other_only:
        res = json.loads(args.out.read_text())
        res["other_finders"] = check_others(args.other, glasses)
        args.out.write_text(json.dumps(res, indent=1) + "\n")
        return
    res = {"glasses": len(glasses), "symmetries": {}}
    worst = dict(finder=0.0, denoiser=0.0)
    same_flag = []
    with torch.no_grad():
        for name, q in d4():
            fmax = dmax = 0.0
            for pos, types, box in glasses:
                n = len(pos)
                perm = rng.permutation(n)
                shift = rng.uniform(0, box)
                new = np.mod((pos @ q.T) + shift, box)[perm]

                def run(p, t):
                    s = Structures(torch.tensor(p)[None], torch.tensor(t).long()[None], torch.tensor(box)[None])  # fmt: skip
                    probs = finder(s).softmax(-1)[0].numpy()
                    disp = denoiser(s, torch.tensor([0.05], dtype=torch.float64))[0].numpy()
                    return probs, disp

                p0, d0 = run(pos, types)
                p1, d1 = run(new, types[perm])
                fmax = max(fmax, float(np.abs(p1 - p0[perm]).max()))
                dmax = max(dmax, float(np.abs(d1 - (d0 @ q.T)[perm]).max() / np.abs(d0).max()))
                for c in range(1, 5):
                    same_flag.append(perm[p1[:, c].argmax()] == p0[:, c].argmax())
            res["symmetries"][name] = dict(finder_max_abs_change=fmax, denoiser_max_rel_error=dmax)
            worst["finder"] = max(worst["finder"], fmax)
            worst["denoiser"] = max(worst["denoiser"], dmax)
            print(f"{name:24s} finder {fmax:.1e}  denoiser {dmax:.1e}", flush=True)
    res["worst"] = worst
    res["same_flagged_atom"] = float(np.mean(same_flag))
    if args.other:
        res["other_finders"] = check_others(args.other, glasses)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["worst"]), "same flag", res["same_flagged_atom"])


if __name__ == "__main__":
    main()
