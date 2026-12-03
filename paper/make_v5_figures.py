"""Figures added for the revised final report (paper/idl_project_v5.tex).

    python paper/make_v5_figures.py            # both
    python paper/make_v5_figures.py network    # or errors

    figures/v5_fig_network.pdf   the model: one network with two heads, one EGNN layer with its
                                 invariant and equivariant parts, training and selection order
    figures/v5_fig_errors.pdf    false positives and false negatives of the chosen finder:
                                 glass scores, ROC, confusion of the five atom roles
The network figure is pd_fig4_network (make_report_figures.py) without the repair network and
in the notation of the revised report. The error figure reads results/finder_errors_20261203/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_report_figures as mrf  # noqa: E402
from figstyle import apply_publication_style, finalize_figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper/figures"
ERR = ROOT / "results/finder_errors_20261203"
SEL = ROOT / "results/finder_selection_20261203/selection.json"


def chosen_errors() -> Path:
    """The error results of the finder chosen on validation (make_v5_numbers.chosen_dir)."""
    import make_v5_numbers

    sel = json.loads(SEL.read_text()) if SEL.exists() else None
    if sel is not None and "best_model_by_validation" not in sel:
        sel = None
    return ERR / make_v5_numbers.chosen_dir(sel)


INK, MUTED = mrf.INK, mrf.MUTED
SCALAR, VECTOR, INPUT, PLAIN = mrf.SCALAR, mrf.VECTOR, mrf.INPUT, mrf.PLAIN
_titled, _chip, _op, _line, _rbox, _block_arrow = (
    mrf._titled, mrf._chip, mrf._op, mrf._line, mrf._rbox, mrf._block_arrow,
)  # fmt: skip


def fig_network() -> None:
    width, height = 5.5, 3.72
    fig = plt.figure(figsize=(width, height))
    ax = mrf._inch_axes(fig, 0, 0, width, height)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")

    def letter(x, y, text):
        fig.text(x / width, y / height, text, fontsize=9, fontweight="bold", va="top", ha="left")

    # (a) the network ----------------------------------------------------------------------
    letter(0.0, height, "a")
    ax.text(0.17, height - 0.04, "One periodic EGNN with two heads", fontsize=7,
            fontweight="bold", va="top")  # fmt: skip
    y1, y2, bh = 3.2, 2.54, 0.58
    _titled(ax, 0.02, y1 - bh / 2, 0.98, bh, "Atom positions",
            [r"$\mathbf{x}_i$ in a periodic box", r"(+ noise $s\,\mathbf{\xi}_i$)*"], INPUT)  # fmt: skip
    _titled(ax, 0.02, y2 - bh / 2, 0.98, bh, "Inputs",
            [r"species $t_i$ (A or B)", r"noise level $s$*"], INPUT)  # fmt: skip
    _titled(ax, 1.2, y1 - bh / 2, 1.75, bh, "Periodic graph",
            [r"neighbours within $r_c$ = 2.5σ (about 22)", r"vector $\mathbf{r}_{ij}$ to nearest copy of $j$",
             r"distance $r_{ij}$: 16 radial functions"], PLAIN)  # fmt: skip
    _titled(ax, 1.2, y2 - bh / 2, 1.75, bh, "Node embedding",
            [r"$E_{t_i}$ (+ function of $s$)*", r"→ MLP → $h_i^0 \in \mathbb{R}^{128}$"],
            PLAIN)  # fmt: skip
    for yy in (y1, y2):
        _block_arrow(ax, 1.02, yy, 1.18, yy)
    sx, sw = 3.17, 1.0
    for k in range(3, -1, -1):
        _rbox(ax, sx + 0.05 * k, y2 - bh / 2 - 0.03 * k + 0.06, sw, y1 - y2 + bh - 0.12,
              SCALAR[0], SCALAR[1], z=1 + (3 - k) * 0.1)  # fmt: skip
    ax.text(sx + sw / 2, y1 + 0.1, "EGNN layer × 4", fontsize=7, fontweight="bold",
            color=SCALAR[1], ha="center", va="center", zorder=5)  # fmt: skip
    ax.text(sx + sw / 2, (y1 + y2) / 2 - 0.02,
            "messages $m_{ij}$, gates $e_{ij}$\nfeatures $h_i^\\ell$\nvector $\\mathbf{v}_i^\\ell$",
            fontsize=6, ha="center", va="center", zorder=5, linespacing=1.3)  # fmt: skip
    _block_arrow(ax, 2.97, y1, sx - 0.02, y1)
    _block_arrow(ax, 2.97, y2, sx - 0.02, y2)
    hx, hw = 4.5, 0.98
    _titled(ax, hx, y1 - bh / 2, hw, bh, "Vector head",
            [r"$\mathbf{d}_i = \Sigma_\ell\, \mathbf{v}_i^\ell$", "denoiser only", "turns with the glass"],
            VECTOR)  # fmt: skip
    _titled(ax, hx, y2 - bh / 2, hw, bh, "Role head",
            [r"MLP($h_i^4$) → 5 roles", "finder", "does not turn"], SCALAR)  # fmt: skip
    ox = sx + sw + 0.17
    _line(ax, [(ox, y1), (hx, y1)], colour=VECTOR[1])
    _line(ax, [(ox, y2), (hx, y2)], colour=SCALAR[1])
    ax.text(0.02, y2 - bh / 2 - 0.1, "* denoiser only; the finder reads the relaxed glass as it is",
            fontsize=5.6, color=MUTED, va="center")  # fmt: skip

    # (b) one layer ------------------------------------------------------------------------
    top = 1.98
    letter(0.0, top + 0.06, "b")
    ax.text(0.17, top, r"One EGNN layer $\ell$  (Equation 3)", fontsize=7, fontweight="bold",
            va="top")  # fmt: skip
    ys = {"hi": 1.66, "hj": 1.43, "rbf": 1.2, "r": 0.89}
    _chip(ax, 0.05, ys["hi"], 0.48, r"$h_i^{\ell-1}$", SCALAR)
    _chip(ax, 0.05, ys["hj"], 0.48, r"$h_j^{\ell-1}$", SCALAR)
    _chip(ax, 0.05, ys["rbf"], 0.48, r"rbf$(r_{ij})$", SCALAR)
    _chip(ax, 0.05, ys["r"], 0.48, r"$\mathbf{r}_{ij}$", VECTOR)
    _op(ax, 0.75, 1.11, 0.42, 0.64, "$\\phi_e$\nMLP", SCALAR)
    for k in ("hi", "hj", "rbf"):
        _line(ax, [(0.53, ys[k]), (0.75, ys[k])])
    _chip(ax, 1.33, 1.43, 0.38, r"$m_{ij}$", SCALAR)
    _line(ax, [(1.17, 1.43), (1.33, 1.43)])
    ax.text(1.25, 1.03, r"× $f_c(r_{ij})$  (3a)", fontsize=5.5, ha="center", va="center",
            color=MUTED)  # fmt: skip
    _op(ax, 1.86, 1.55, 0.52, 0.26, r"$K_0^{-1}\Sigma_j\, e_{ij} m_{ij}$")
    _op(ax, 2.52, 1.55, 0.34, 0.26, r"$\phi_h$", SCALAR)
    _line(ax, [(1.71, 1.48), (1.78, 1.68), (1.86, 1.68)])
    _line(ax, [(2.38, 1.68), (2.52, 1.68)])
    _chip(ax, 2.98, 1.68, 0.42, r"$h_i^{\ell}$", SCALAR)
    _line(ax, [(2.86, 1.68), (2.98, 1.68)])
    ax.text(2.12, 1.87, r"gate $e_{ij}$ (3b)", fontsize=5.5, ha="center", color=MUTED)
    ax.text(2.69, 1.87, r"(3c)", fontsize=5.5, ha="center", color=MUTED)
    _op(ax, 1.86, 1.06, 0.36, 0.26, r"$\phi_x$", SCALAR)
    _line(ax, [(1.71, 1.38), (1.78, 1.19), (1.86, 1.19)])
    _op(ax, 2.34, 0.76, 0.52, 0.26, r"$K_0^{-1}\Sigma_j\, \mathbf{r}_{ij}\,\phi_x f_c$", VECTOR)
    _line(ax, [(2.22, 1.19), (2.6, 1.19), (2.6, 1.02)])
    ax.text(2.65, 1.105, "a number", fontsize=5.5, color=MUTED, va="center")
    _line(ax, [(0.53, ys["r"]), (2.34, ys["r"])], colour=VECTOR[1])
    ax.text(1.35, ys["r"] - 0.05, r"enters only here, linearly", fontsize=5.3, color=VECTOR[1],
            ha="center", va="top")  # fmt: skip
    _chip(ax, 2.98, 0.89, 0.42, r"$\mathbf{v}_i^\ell$", VECTOR)
    _line(ax, [(2.86, 0.89), (2.98, 0.89)], colour=VECTOR[1])
    ax.text(2.6, 0.66, "(3d)", fontsize=5.5, ha="center", color=MUTED)
    _chip(ax, 0.05, 0.5, 0.3, "", SCALAR, h=0.12)
    ax.text(0.4, 0.5, "invariant: unchanged by shift, turn, mirror, renumbering", fontsize=5.8,
            va="center")  # fmt: skip
    _chip(ax, 0.05, 0.3, 0.3, "", VECTOR, h=0.12)
    ax.text(0.4, 0.3, r"equivariant: turns with the glass ($\mathbf{v} \to Q\mathbf{v}$)",
            fontsize=5.8, va="center")  # fmt: skip

    # (c) training and selection -----------------------------------------------------------
    cx, cw, ch = 3.72, 1.76, 0.47
    mrf_letter = letter
    mrf_letter(cx - 0.2, top + 0.06, "c")
    ax.text(cx, top, "Training and selection", fontsize=7, fontweight="bold", va="top")
    yb = (1.27, 0.7, 0.13)
    _titled(ax, cx, yb[0], cw, ch, "1  Denoiser",
            ["defect-free glass + noise → the shift", "squared error, 40,000 updates"], PLAIN)  # fmt: skip
    _titled(ax, cx, yb[1], cw, ch, "2  Finder",
            ["relaxed defect → role of every atom", "weighted cross-entropy, 60,000 upd."], SCALAR)  # fmt: skip
    _titled(ax, cx, yb[2], cw, ch, "3  Model selection",
            ["29 trained finders of 3 kinds", "best on validation defects"], INPUT)  # fmt: skip
    lx = cx - 0.1
    ax.plot([cx, lx, lx], [yb[0] + ch / 2, yb[0] + ch / 2, yb[1] + ch / 2], color=INK, lw=0.7,
            zorder=2, solid_capstyle="butt")  # fmt: skip
    _line(ax, [(lx, yb[1] + ch / 2), (cx, yb[1] + ch / 2)])
    ax.text(lx - 0.04, (yb[0] + yb[1] + ch) / 2, "weights", fontsize=5.6, color=MUTED,
            rotation=90, ha="right", va="center")  # fmt: skip
    _line(ax, [(cx + cw / 2, yb[1]), (cx + cw / 2, yb[2] + ch)])
    finalize_figure(fig, FIG / "v5_fig_network")


ROLE_SHORT = ("intact", "next to\nempty site", "extra", "displaced", "wrong\nspecies")
TYPE_COLOUR = {  # one colour per defect type, the same in every panel
    "vacancy": ("#2A78D6", "Vacancy"),
    "interstitial": ("#EB6834", "Interstitial"),
    "antisite": ("#6250D6", "Antisite"),
    "frenkel": ("#1BAF7A", "Displacement"),
}


def fig_errors() -> None:
    err = chosen_errors()
    res = json.loads((err / "errors.json").read_text())
    rows = [line.split(",") for line in (err / "glass_scores.csv").read_text().splitlines()[1:]]
    score = {}
    for split, name, cal, raw in rows:
        if split == "test":
            score.setdefault(name, []).append((float(cal), float(raw)))
    score = {k: np.array(v) for k, v in score.items()}
    tau = res["glass"]["calibrated"]["threshold_from_validation"]

    fig, axes = plt.subplots(
        1, 3, figsize=(5.5, 2.05), gridspec_kw=dict(width_ratios=[1.15, 1, 1.2])
    )
    # (a) glass scores, calibrated: defect-free against defected
    ax = axes[0]
    bins = np.linspace(0, 1, 21)
    defected = np.concatenate([score[k][:, 0] for k in TYPE_COLOUR])
    ax.hist(
        defected,
        bins=bins,
        density=True,
        color="#2A78D6",
        alpha=0.55,
        label=f"defected ({len(defected)})",
    )
    ax.hist(score["defect-free"][:, 0], bins=bins, density=True, histtype="step", lw=1.2, color=INK,
            label=f"defect-free ({len(score['defect-free'])})")  # fmt: skip
    for t, style, lab in ((0.5, "--", "τ = 0.5"), (tau, ":", f"τ = {tau:.2f} (val.)")):
        ax.axvline(t, color=MUTED, ls=style, lw=0.9)
        ax.text(
            t + 0.025,
            ax.get_ylim()[1] * 0.97,
            lab,
            fontsize=5.3,
            color=MUTED,
            rotation=90,
            va="top",
        )
    ax.set_xlabel(r"glass score $S=\max_i(1-P_{i0})$")
    ax.set_ylabel("density")
    ax.legend(frameon=False, fontsize=5.3, loc="center left", bbox_to_anchor=(0.54, 0.55), handlelength=1.0,
              handletextpad=0.4)  # fmt: skip
    # (b) ROC per type, calibrated, with the two thresholds
    ax = axes[1]
    neg = score["defect-free"][:, 0]
    for k, (colour, label) in TYPE_COLOUR.items():
        pos = score[k][:, 0]
        thr = np.unique(np.concatenate([pos, neg, [0, 1.01]]))[::-1]
        tpr = [(pos >= t).mean() for t in thr]
        fpr = [(neg >= t).mean() for t in thr]
        ax.plot(fpr, tpr, color=colour, lw=1.0, label=label)
        for t, marker in ((0.5, "o"), (tau, "s")):
            ax.plot(
                (neg >= t).mean(),
                (pos >= t).mean(),
                marker,
                ms=3,
                color=colour,
                mfc="white",
                mew=0.9,
            )
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.6, ls=":")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.legend(frameon=False, fontsize=5.3, loc="lower right", handlelength=1.2)
    # (c) atom roles: confusion matrix, rows normalised
    ax = axes[2]
    conf = np.array(
        res["splits"]["test"]["atoms"]["confusion_true_rows_predicted_columns"], dtype=float
    )
    frac = conf / conf.sum(1, keepdims=True)
    ax.imshow(frac, cmap=mrf.BLUES, vmin=0, vmax=1)
    for a in range(5):
        for b in range(5):
            v = frac[a, b]
            ax.text(b, a, f"{100 * v:.0f}" if v >= 0.005 else "0", ha="center", va="center", fontsize=5.3,
                    color="white" if v > 0.55 else INK)  # fmt: skip
    ax.set_xticks(range(5), ROLE_SHORT, fontsize=4.8, rotation=0)
    ax.set_yticks(range(5), [f"{r.replace(chr(10), ' ')} ({int(conf[i].sum()):,})" for i, r in enumerate(ROLE_SHORT)], fontsize=4.8)  # fmt: skip
    ax.set_xlabel("predicted role", fontsize=6)
    ax.set_title("rows: true role (atoms), in %", fontsize=5.8, pad=3)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i, a in enumerate(axes):
        a.text((-0.24, -0.32, -0.3)[i], 1.06, "abc"[i], transform=a.transAxes, fontsize=9, fontweight="bold", va="top")  # fmt: skip
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.2, top=0.9, wspace=0.62)
    finalize_figure(fig, FIG / "v5_fig_errors")


def main() -> None:
    apply_publication_style()
    which = set(sys.argv[1:]) or {"network", "errors"}
    if "network" in which:
        fig_network()
    if "errors" in which and (chosen_errors() / "errors.json").exists():
        fig_errors()
    print("figures in", FIG)


if __name__ == "__main__":
    main()
