"""False positives and false negatives of the finder, at three levels.

    python scripts/pilots/finder_errors.py --out results/finder_errors_<date> [--finder ckpt]

The finder is the EGNN of the report (60,000 updates), with the logit adjustment
(calibrated) unless a line says raw. Validation and test splits, real defects only.

1. Locating one defect (the measure of the report). The finder flags the atom with the
   highest probability of the defect's role; a false negative (miss) is a flag more than
   1.5 sigma from both defect sites. For every miss: how far the flag is, whether the flagged
   atom carries a defect label at all, and where its energy ranks in its own glass. Also the
   fraction found when the three or five highest atoms may be checked.
2. Labelling every atom. Predicted role = the role with the highest probability. A 5 x 5
   confusion matrix of true against predicted role over all atoms of the defected glasses and
   of the defect-free glasses; precision and recall of each role; intact atoms called
   defective (false positive atoms) per glass.
3. Is a glass defective? Score = the highest probability over atoms that an atom is not
   intact. Threshold 0.5, and a threshold chosen on validation (largest true positive rate
   minus false positive rate), applied unchanged to test. False positives are defect-free
   glasses flagged; false negatives are defected glasses not flagged, by defect type. ROC
   points for the figure. About 5 minutes on 4 CPU cores.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("eval_pd", ROOT / "scripts/eval_point_defects.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

DATA = ROOT / "data/ka2d_256_point_defects"
FINDER = ROOT / "results/kaggle_pd_20261110-1042Z/training/pd_detect_v2/ema.pt"
ROLES = ("intact", "near_vacancy", "interstitial", "displaced", "wrong_species")
INTACT = int(ev.AtomRole.INTACT)


def clean_glasses(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Defect-free originals of every glass that appears in the split (one each)."""
    seen: dict[int, tuple] = {}
    for d in data.values():
        for i, g in enumerate(d.glass.tolist()):
            if g not in seen:
                seen[g] = (d.orig_pos[i].numpy(), d.orig_types[i].numpy(), d.box[i].numpy())
    keys = sorted(seen)
    return tuple(np.stack([seen[g][j] for g in keys]) for j in range(3))  # type: ignore[return-value]


def uncalibrate(p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Raw probabilities from calibrated ones: softmax(z) is proportional to softmax(z - log w) * w."""
    q = p * w
    return q / q.sum(-1, keepdims=True)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort() + 1.0
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def roc(pos: np.ndarray, neg: np.ndarray) -> dict:
    thr = np.unique(np.concatenate([pos, neg, [0.0, 1.0]]))[::-1]
    tpr = [(pos >= t).mean() for t in thr]
    fpr = [(neg >= t).mean() for t in thr]
    return dict(threshold=thr.round(5).tolist(), tpr=np.round(tpr, 4).tolist(), fpr=np.round(fpr, 4).tolist())  # fmt: skip


def energy_rank(pos, types, box, mu, sd) -> np.ndarray:
    """Per atom: the fraction of atoms of the same glass with a lower energy z-score."""
    z = ev.energy_z(pos, types, box, mu, sd)
    return (z.argsort(-1).argsort(-1)) / (z.shape[-1] - 1)


def split_errors(models: ev.Models, w: np.ndarray, split: str) -> tuple[dict, dict]:
    data = ev.real_defects(ev.load_point_defects(str(DATA / f"{split}.npz")))
    cpos, ctypes, cbox = clean_glasses(data)
    e = ev.ka_energy(ev.Structures(torch.as_tensor(cpos), torch.as_tensor(ctypes).long(), torch.as_tensor(cbox)), per_atom=True).numpy()  # fmt: skip
    mu = np.array([e[ctypes == s].mean() for s in (0, 1)])
    sd = np.array([e[ctypes == s].std() for s in (0, 1)])
    p_clean = models.role_prob(cpos, ctypes, cbox)
    out: dict = {"defects": {}, "defect_free_glasses": len(cpos)}
    conf = np.zeros((5, 5), dtype=np.int64)
    conf += np.bincount(INTACT * 5 + p_clean.argmax(-1).ravel(), minlength=25).reshape(5, 5)
    glass_scores: dict = {"calibrated": {}, "raw": {}}
    fp_atoms_defected = []
    for kind, d in data.items():
        pos, types, box, sites = d.pos.numpy(), d.types.numpy(), d.box.numpy(), d.sites.numpy()
        role = d.role.numpy()
        p = models.role_prob(pos, types, box)
        m = np.arange(len(pos))
        target = int(ev.REPAIR_ROLE[d.kind])
        score = p[..., target]
        order = np.argsort(-score, -1)
        dsite = np.stack([np.linalg.norm(ev.wrap(pos - sites[:, k][:, None], box[:, None]), axis=-1) for k in range(2)]).min(0)  # fmt: skip
        near = dsite < ev.HIT_RADIUS
        found = {k: near[m[:, None], order[:, :k]].any(-1) for k in (1, 3, 5)}
        flag = order[:, 0]
        miss = ~found[1]
        rank = energy_rank(pos, types, box, mu, sd)
        true_rank = np.array([rank[i][role[i] == target].max() for i in m])
        flag_prob = score[m, flag]
        out["defects"][kind] = dict(
            defects=int(len(pos)),
            found_top1=round(float(found[1].mean()), 4),
            found_top3=round(float(found[3].mean()), 4),
            found_top5=round(float(found[5].mean()), 4),
            misses=int(miss.sum()),
            miss_flag_distance_median=round(float(np.median(dsite[m, flag][miss])), 2),
            miss_flag_distance_q25_q75=np.round(np.percentile(dsite[m, flag][miss], [25, 75]), 2).tolist(),
            miss_flag_on_labelled_defect_atom=round(float((role[m, flag][miss] != INTACT).mean()), 4),
            miss_flag_energy_rank_median=round(float(np.median(rank[m, flag][miss])), 3),
            miss_flag_in_top10pct_energy=round(float((rank[m, flag][miss] >= 0.9).mean()), 4),
            true_defect_atom_energy_rank_median=round(float(np.median(true_rank)), 3),
            flag_prob_median_found=round(float(np.median(flag_prob[~miss])), 3),
            flag_prob_median_missed=round(float(np.median(flag_prob[miss])), 3),
            flag_prob_auc_found_vs_missed=round(auc(flag_prob[~miss], flag_prob[miss]), 3),
            found_when_flag_prob_above_half=round(float(found[1][flag_prob > 0.5].mean()), 4) if (flag_prob > 0.5).any() else None,  # fmt: skip
            share_with_flag_prob_above_half=round(float((flag_prob > 0.5).mean()), 4),
        )  # fmt: skip
        conf += np.bincount(role.ravel() * 5 + p.argmax(-1).ravel(), minlength=25).reshape(5, 5)
        fp_atoms_defected.append(((role == INTACT) & (p.argmax(-1) != INTACT)).sum(-1))
        glass_scores["calibrated"][kind] = (1 - p[..., INTACT]).max(-1)
        glass_scores["raw"][kind] = (1 - uncalibrate(p, w)[..., INTACT]).max(-1)
    glass_scores["calibrated"]["defect-free"] = (1 - p_clean[..., INTACT]).max(-1)
    glass_scores["raw"]["defect-free"] = (1 - uncalibrate(p_clean, w)[..., INTACT]).max(-1)
    tp = np.diag(conf)
    out["atoms"] = dict(
        roles=list(ROLES),
        confusion_true_rows_predicted_columns=conf.tolist(),
        recall={r: round(float(tp[i] / max(conf[i].sum(), 1)), 4) for i, r in enumerate(ROLES)},
        precision={r: round(float(tp[i] / max(conf[:, i].sum(), 1)), 4) for i, r in enumerate(ROLES)},
        intact_called_defective_per_defect_free_glass=round(float((p_clean.argmax(-1) != INTACT).sum(-1).mean()), 3),  # fmt: skip
        intact_called_defective_per_defected_glass=round(float(np.concatenate(fp_atoms_defected).mean()), 3),  # fmt: skip
        defect_free_glasses_with_any_atom_called_defective=round(float((p_clean.argmax(-1) != INTACT).any(-1).mean()), 4),  # fmt: skip
    )  # fmt: skip
    return out, glass_scores


def glass_table(scores: dict, thr: float) -> dict:
    neg = scores["defect-free"]
    rows = {"defect-free": dict(glasses=len(neg), false_positives=int((neg >= thr).sum()),
                                true_negatives=int((neg < thr).sum()),
                                false_positive_rate=round(float((neg >= thr).mean()), 4))}  # fmt: skip
    pooled = []
    for kind, s in scores.items():
        if kind == "defect-free":
            continue
        pooled.append(s)
        rows[kind] = dict(glasses=len(s), true_positives=int((s >= thr).sum()),
                          false_negatives=int((s < thr).sum()),
                          true_positive_rate=round(float((s >= thr).mean()), 4),
                          auc=round(auc(s, neg), 3))  # fmt: skip
    s = np.concatenate(pooled)
    rows["all defected"] = dict(glasses=len(s), true_positives=int((s >= thr).sum()),
                                false_negatives=int((s < thr).sum()),
                                true_positive_rate=round(float((s >= thr).mean()), 4),
                                auc=round(auc(s, neg), 3))  # fmt: skip
    return rows


def best_threshold(scores: dict) -> float:
    neg = scores["defect-free"]
    pos = np.concatenate([s for k, s in scores.items() if k != "defect-free"])
    thr = np.unique(np.concatenate([pos, neg]))
    j = [(pos >= t).mean() - (neg >= t).mean() for t in thr]
    return float(thr[int(np.argmax(j))])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument(
        "--finder", type=Path, default=FINDER, help="checkpoint (default: the EGNN, 60,000 updates)"
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    finder = args.finder.resolve()
    log_prior, info = ev.finder_log_prior(str(finder), DATA)
    w = np.exp(log_prior.numpy())
    models = ev.Models(str(finder), str(finder), threads=args.threads, device="cpu", log_prior=log_prior, do_heal=False)  # fmt: skip
    res: dict = {"finder": str(finder.relative_to(ROOT)), "class_weights": info, "splits": {}}
    scores = {}
    for split in ("val", "test"):
        res["splits"][split], scores[split] = split_errors(models, w, split)
        print(split, "done", flush=True)
    res["glass"] = {}
    for kind in ("calibrated", "raw"):
        chosen = best_threshold(scores["val"][kind])
        res["glass"][kind] = dict(
            threshold_half=dict(
                val=glass_table(scores["val"][kind], 0.5),
                test=glass_table(scores["test"][kind], 0.5),
            ),  # fmt: skip
            threshold_from_validation=round(chosen, 4),
            threshold_chosen=dict(
                val=glass_table(scores["val"][kind], chosen),
                test=glass_table(scores["test"][kind], chosen),
            ),  # fmt: skip
            roc_test=roc(
                np.concatenate([s for k, s in scores["test"][kind].items() if k != "defect-free"]),
                scores["test"][kind]["defect-free"],
            ),  # fmt: skip
        )
    (args.out / "errors.json").write_text(json.dumps(res, indent=1) + "\n")
    with open(args.out / "glass_scores.csv", "w") as f:
        f.write("split,set,score_calibrated,score_raw\n")
        for split in ("val", "test"):
            for k in scores[split]["calibrated"]:
                for a, b in zip(
                    scores[split]["calibrated"][k], scores[split]["raw"][k], strict=True
                ):
                    f.write(f"{split},{k},{a:.6f},{b:.6f}\n")
    print(json.dumps({s: res["splits"][s]["defects"] for s in res["splits"]}, indent=1))
    print(json.dumps(res["splits"]["test"]["atoms"], indent=1))
    for kind in ("calibrated", "raw"):
        g = res["glass"][kind]
        print(kind, "threshold from val", g["threshold_from_validation"])
        print(json.dumps(g["threshold_half"]["test"], indent=1))
        print(json.dumps(g["threshold_chosen"]["test"], indent=1))


if __name__ == "__main__":
    main()
