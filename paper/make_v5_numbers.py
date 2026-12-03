"""Numbers and tables of the revised final report (idl_project_v5.tex): finder only.

    python paper/make_v5_numbers.py

Reads
    results/finder_selection_20261203/selection.json   scripts/pilots/finder_selection.py
    results/finder_errors_20261203/errors.json         scripts/pilots/finder_errors.py
    results/finder_errors_20261203/symmetry.json       scripts/pilots/equivariance_check.py
    paper/data/pd_report_results.json                  the test results of the long report
and writes
    paper/v5_numbers.tex          \\pdset{key}{value}, used as \\pd{key}
    paper/v5_table_found.tex      defects found on test, finder against the classical measures
    paper/v5_table_selection.tex  every candidate finder on validation (and test)
    paper/v5_table_errors.tex     false negatives and false positives of the chosen finder
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
from make_final_numbers import KINDS, pct  # noqa: E402

SEL = ROOT / "results/finder_selection_20261203"
ERR = ROOT / "results/finder_errors_20261203"
LABEL = dict(vacancy="Vacancy", interstitial="Interstitial", antisite="Antisite", frenkel="Displacement")  # fmt: skip

# family name in selection.json -> (row label, start, updates, macro key)
FAMILIES = [
    ("EGNN from denoiser, 60,000 updates", "EGNN (main finder)", "denoiser", "60,000", "main"),
    ("EGNN from denoiser, 20,000 updates", "EGNN", "denoiser", "20,000", "den20"),
    ("EGNN from random weights, 20,000 updates", "EGNN", "random", "20,000", "scr"),
    ("Transformer, 20,000 updates", "Transformer", "random", "20,000", "tr"),
    ("CNN, 20,000 updates", "CNN", "random", "20,000", "cnn"),
    ("Ablation: reference, 2,000 updates", "EGNN (reference)", "denoiser", "2,000", "abl-ref"),
    ("Ablation: scratch, 2,000 updates", "EGNN", "random", "2,000", "abl-scr"),
    ("Ablation: layers2, 2,000 updates", "EGNN, 2 layers", "random", "2,000", "abl-l2"),
    ("Ablation: layers1, 2,000 updates", "EGNN, 1 layer", "random", "2,000", "abl-l1"),
    ("Ablation: no_weights, 2,000 updates", "EGNN, no class weights", "denoiser", "2,000", "abl-nw"),
    ("Ablation: real_only, 2,000 updates", "EGNN, undone displ.\\ left out", "denoiser", "2,000", "abl-real"),
]  # fmt: skip
ORDER = ("vacancy", "interstitial", "antisite", "frenkel")


def power10(x: float) -> str:
    """1.3e-15 -> $10^{-15}$ (the order of magnitude, rounded up)."""
    return f"$10^{{{int(np.ceil(np.log10(x)))}}}$" if x > 0 else "0"


def p1(x: float) -> str:
    return f"{100 * x:.1f}"


MAIN = "EGNN, from denoiser, 60k"  # the finder of the earlier reports (one run)
NAMES = {"attention": "Transformer", "cnn": "CNN", "egnn_scratch": "EGNN (random start)"}


def chosen_dir(sel: dict | None) -> str:
    """Folder of results/finder_errors_20261203 that holds the chosen finder's errors."""
    best = sel["best_model_by_validation"] if sel else MAIN
    if best == MAIN:
        return "egnn_from_denoiser"
    key, seed = best.rsplit(" s", 1)
    return {"attention": "transformer", "cnn": "cnn", "egnn_scratch": "egnn_random"}[
        key
    ] + f"_s{seed}"


def chosen_label(name: str) -> str:
    """'attention s1' -> 'Transformer, seed 1'; the main EGNN keeps its name."""
    if name == MAIN:
        return "EGNN (from denoiser)"
    key, seed = name.rsplit(" s", 1)
    return f"{NAMES.get(key, key)}, seed {seed}"


def found_table(sel: dict | None, num: dict) -> str:
    """Test defects found by the finder chosen on validation (and the main EGNN, if that was
    not chosen) against the classical measures, with intervals and Holm-corrected tests."""
    import make_report_numbers as mrn

    res = json.loads((ROOT / "paper/data/pd_report_results.json").read_text())["kinds"]
    best = sel["best_model_by_validation"] if sel else MAIN
    learned = [best] + ([MAIN] if best != MAIN else [])
    rng = np.random.default_rng(0)
    cells: dict = {}
    tests: list = []
    for k in KINDS:
        glass = mrn.join(mrn.pieces("finder", k), "each", "glass")
        each = {
            MAIN: mrn.join(mrn.pieces("finder", k), "each", "found", "model"),
            "geometry": mrn.join(mrn.pieces("baseline", k), "geometry", "found_each"),
            "bonds": mrn.join(mrn.pieces("bonds", k), "bonds", "found_each"),
            "energy": mrn.join(mrn.pieces("finder", k), "each", "found", "energy"),
        }
        if best != MAIN:
            each[best] = sel["models"][best]["test_each"][k]
        cells[k] = {}
        for m, e in each.items():
            lo, hi = mrn.interval(e, glass, rng)
            cells[k][m] = (float(np.mean(e)), lo, hi)
        for m in ("geometry", "bonds", "energy"):
            tests.append((k, m, mrn.mcnemar(each[best], each[m])["p"]))
        if best != MAIN:
            t = mrn.mcnemar(each[best], each[MAIN])
            num[f"chosen-vs-main-p-{k}"] = mrn.p_text(t["p"])
            num[f"chosen-vs-main-{k}"] = f"{100 * (cells[k][best][0] - cells[k][MAIN][0]):+.1f}"
    if best != MAIN:
        a = np.concatenate([sel["models"][best]["test_each"][k] for k in KINDS])
        b = np.concatenate(
            [mrn.join(mrn.pieces("finder", k), "each", "found", "model") for k in KINDS]
        )
        t = mrn.mcnemar(a, b)
        num["chosen-vs-main-p-all"] = mrn.p_text(t["p"])
        num["chosen-vs-main-all"] = f"{100 * (a.mean() - b.mean()):+.1f}"
    holm = mrn.holm([p for *_, p in tests])
    for (k, m, _), ph in zip(tests, holm, strict=True):
        num[f"chosen-p-{k}-{m}"] = mrn.p_text(ph)
    worst = max(ph for (k, _, _), ph in zip(tests, holm, strict=True) if k != "frenkel")
    num["chosen-p-worst"] = mrn.p_text(worst)
    leads = {k: cells[k][best][0] - max(cells[k][m][0] for m in ("geometry", "bonds", "energy")) for k in KINDS}  # fmt: skip
    num["chosen-lead-min"] = f"{100 * min(leads[k] for k in KINDS if k != 'frenkel'):.0f}"
    num["chosen-lead-max"] = f"{100 * max(leads[k] for k in KINDS if k != 'frenkel'):.0f}"
    for k in KINDS:
        num[f"chosen-found-{k}"] = pct(cells[k][best][0])
        num[f"chosen-found-{k}-lo"] = f"{100 * cells[k][best][1]:.0f}"
        num[f"chosen-found-{k}-hi"] = f"{100 * cells[k][best][2]:.0f}"
    n_all = sum(len(sel["models"][best]["test_each"][k]) for k in KINDS) if sel else None
    if sel:
        num["chosen-found-all"] = p1(sel["models"][best]["test"]["all"])
        num["chosen-val-all"] = p1(sel["models"][best]["val"]["all"])
        num["chosen-n-test"] = str(n_all)
    num["chosen-name"] = chosen_label(best)
    head = " & ".join(
        chosen_label(m) if m != MAIN or best == MAIN else "EGNN (from denoiser)" for m in learned
    )
    rows = []
    for k in KINDS:
        order = [*learned, "geometry", "bonds", "energy"]
        top = max(order, key=lambda m: cells[k][m][0])
        out = []
        for m in order:
            r, lo, hi = cells[k][m]
            v = pct(r)
            v = f"\\textbf{{{v}}}" if m == top else v
            out.append(f"{v} {{\\scriptsize[{100 * lo:.0f}, {100 * hi:.0f}]}}")
        rows.append(f"{LABEL[k]} & {res[k]['n']} & " + " & ".join(out) + " \\\\")
    cols = "c" * (len(learned) + 3)
    chosen_note = (
        "First column: the finder chosen on validation (Table~\\ref{tab:selection}); second: the EGNN "
        "that starts from the denoiser, for comparison. "
        if best != MAIN
        else "The learned finder is the one chosen on validation (Table~\\ref{tab:selection}). "
    )
    return (
        "% written by make_v5_numbers.py\n\\begin{table}[t]\n\\centering\n"
        "\\caption{Test defects found (\\%): the flagged atom lies within $1.5\\sigma$ of the defect "
        "(for a displacement, of either end). "
        + chosen_note
        + "Brackets: 95\\% intervals over test "
        "glasses. Bold: the best method. Only the atom energy uses the potential. Displacements: the "
        "\\pd{n-frenkel} that left a defect; \\pd{fp-n-pair} of them leave a vacancy--interstitial pair "
        "by the occupancy rule. A random atom is this close in \\pd{chance-min}--\\pd{chance-max}\\% of cases.}\n"
        "\\label{tab:found}\n\\footnotesize\\setlength{\\tabcolsep}{2.6pt}\n"
        f"\\begin{{tabular}}{{@{{}}lc{cols}@{{}}}}\n\\toprule\n"
        f"Defect & $n$ & {head} & Cell size & Unlike neighb. & Atom energy \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )


def selection_table(sel: dict, num: dict) -> str:
    fam = sel["families"]
    best = max(fam, key=lambda f: fam[f]["val_all"])
    rows, prev = [], None
    for name, label, start, updates, key in FAMILIES:
        if name not in fam:
            continue
        r = fam[name]
        group = "long" if updates != "2,000" else "short"
        if prev and group != prev:
            rows.append("\\addlinespace")
        prev = group
        sd = f" $\\pm$ {100 * r['val_all_sd']:.1f}" if r["val_all_sd"] is not None else ""
        allv = p1(r["val_all"]) + sd
        allv = f"\\textbf{{{allv}}}" if name == best else allv
        cells = " & ".join(p1(r[f"val_{k}"]) for k in ORDER)
        rows.append(f"{label} & {start} & {updates} & {r['runs']} & {cells} & {allv} & {p1(r['test_all'])} \\\\")  # fmt: skip
        for k in (*ORDER, "all"):
            num[f"sel-{key}-val-{k}"] = p1(r[f"val_{k}"])
            num[f"sel-{key}-test-{k}"] = p1(r[f"test_{k}"])
        if r["val_all_sd"] is not None:
            num[f"sel-{key}-val-sd"] = f"{100 * r['val_all_sd']:.1f}"
            num[f"sel-{key}-test-sd"] = f"{100 * r['test_all_sd']:.1f}"
    ranked = sorted(fam.values(), key=lambda r: -r["val_all"])
    num["sel-top3-gap"] = f"{100 * (ranked[0]['val_all'] - ranked[2]['val_all']):.1f}"
    v = ranked[0]["val_all"]
    n_val = sum(sel["defects"]["val"].values())
    num["sel-se"] = f"{100 * np.sqrt(v * (1 - v) / n_val):.1f}"
    num["sel-max-gap"] = f"{100 * max(abs(r['val_all'] - r['test_all']) for r in fam.values()):.1f}"
    sds = [r["val_all_sd"] for r in fam.values() if r["val_all_sd"] is not None]
    num["sel-max-sd"] = f"{100 * max(sds):.1f}" if sds else "--"
    long = [
        r["val_all_sd"] for f, r in fam.items() if r["val_all_sd"] is not None and "20,000" in f
    ]
    num["sel-max-sd-long"] = f"{100 * max(long):.1f}" if long else "--"
    num["sel-n"] = str(len(sel["models"]))
    num["sel-n-families"] = str(len(fam))
    num["sel-n-val"] = str(sum(sel["defects"]["val"].values()))
    num["sel-best"] = dict((f[0], f[1]) for f in FAMILIES).get(best, best)
    return (
        "% written by make_v5_numbers.py\n\\begin{table}[t]\n\\centering\n"
        "\\caption{Model selection. Every trained finder labels the \\pd{sel-n-val} real validation defects "
        "(calibrated); the table gives the share found (\\%). Rows with three runs are the mean over three "
        "random seeds, with the spread (standard deviation) after the $\\pm$. The finder is chosen by the "
        "validation column in bold; the last column, test defects, was not used to choose. Lower block: "
        "short runs that change one setting (ablations).}\n"
        "\\label{tab:selection}\n\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
        "\\begin{tabularx}{\\linewidth}{@{}>{\\raggedright\\arraybackslash}Xllccccccc@{}}\n\\toprule\n"
        " & & & & \\multicolumn{5}{c}{Validation (found, \\%)} & Test \\\\\n"
        "\\cmidrule(lr){5-9}\\cmidrule(l){10-10}\n"
        "Finder & Start & Updates & Runs & Vac. & Int. & Anti. & Displ. & All & All \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabularx}\n\\end{table}\n"
    )


def error_numbers(err: dict, num: dict, pre: str = "") -> None:
    """pre = "" for the chosen finder, "egnn-" for the EGNN from the denoiser."""
    for split in ("val", "test"):
        for k, d in err["splits"][split]["defects"].items():
            s = f"err-{split}-{k}"
            num[f"{pre}{s}-n"] = str(d["defects"])
            num[f"{pre}{s}-found"] = p1(d["found_top1"])
            num[f"{pre}{s}-top3"] = p1(d["found_top3"])
            num[f"{pre}{s}-top5"] = p1(d["found_top5"])
            num[f"{pre}{s}-misses"] = str(d["misses"])
            num[f"{pre}{s}-missdist"] = f"{d['miss_flag_distance_median']:.1f}"
            num[f"{pre}{s}-misslabelled"] = pct(d["miss_flag_on_labelled_defect_atom"])
            num[f"{pre}{s}-missenergy"] = pct(d["miss_flag_in_top10pct_energy"])
            num[f"{pre}{s}-probauc"] = f"{d['flag_prob_auc_found_vs_missed']:.2f}"
            num[f"{pre}{s}-probhalf-share"] = pct(d["share_with_flag_prob_above_half"])
            if d["found_when_flag_prob_above_half"] is not None:
                num[f"{pre}{s}-probhalf-found"] = pct(d["found_when_flag_prob_above_half"])
        dd = err["splits"][split]["defects"]
        tot = sum(d["defects"] for d in dd.values())
        num[f"{pre}err-{split}-all-misses"] = str(sum(d["misses"] for d in dd.values()))
        e = sum(d["miss_flag_in_top10pct_energy"] * d["misses"] for d in dd.values())
        num[f"{pre}err-{split}-all-missenergy"] = (
            f"{100 * e / sum(d['misses'] for d in dd.values()):.0f}"
        )
        num[f"{pre}err-{split}-all-top3"] = p1(
            sum(d["found_top3"] * d["defects"] for d in dd.values()) / tot
        )
        num[f"{pre}err-{split}-all-top5"] = p1(
            sum(d["found_top5"] * d["defects"] for d in dd.values()) / tot
        )
        a = err["splits"][split]["atoms"]
        conf = np.array(a["confusion_true_rows_predicted_columns"])
        num[f"{pre}err-{split}-intact-atoms"] = f"{conf[0].sum():,}"
        num[f"{pre}err-{split}-fp-atoms"] = str(int(conf[0, 1:].sum()))
        num[f"{pre}err-{split}-displaced-predicted"] = str(int(conf[:, 3].sum()))
        for r in a["recall"]:
            num[f"{pre}err-{split}-recall-{r.replace('_', '')}"] = pct(a["recall"][r])
            num[f"{pre}err-{split}-precision-{r.replace('_', '')}"] = pct(a["precision"][r])
        num[f"{pre}err-{split}-fpatoms-clean"] = (
            f"{a['intact_called_defective_per_defect_free_glass']:.2f}"
        )
        num[f"{pre}err-{split}-fpatoms-defected"] = (
            f"{a['intact_called_defective_per_defected_glass']:.2f}"
        )
        num[f"{pre}err-{split}-clean-anyatom"] = pct(
            a["defect_free_glasses_with_any_atom_called_defective"]
        )
    for kind in ("calibrated", "raw"):
        g = err["glass"][kind]
        short = "cal" if kind == "calibrated" else "raw"
        num[f"{pre}glass-{short}-tau"] = f"{g['threshold_from_validation']:.2f}"
        for tname, tab in (("half", g["threshold_half"]), ("val", g["threshold_chosen"])):
            for split in ("val", "test"):
                t = tab[split]
                pre_ = f"glass-{short}-{tname}-{split}"
                num[f"{pre}{pre_}-fp"] = str(t["defect-free"]["false_positives"])
                num[f"{pre}{pre_}-fpr"] = pct(t["defect-free"]["false_positive_rate"])
                num[f"{pre}{pre_}-clean"] = str(t["defect-free"]["glasses"])
                for k in (*ORDER, "all defected"):
                    kk = k.replace("all defected", "all")
                    num[f"{pre}{pre_}-{kk}-fn"] = str(t[k]["false_negatives"])
                    num[f"{pre}{pre_}-{kk}-tpr"] = pct(t[k]["true_positive_rate"])
                    num[f"{pre}{pre_}-{kk}-n"] = str(t[k]["glasses"])
                    num[f"{pre}glass-{short}-{split}-{kk}-auc"] = f"{t[k]['auc']:.2f}"


def errors_table(err: dict) -> str:
    te = err["splits"]["test"]["defects"]
    gc, gr = err["glass"]["calibrated"], err["glass"]["raw"]
    rows = []
    for k in ORDER:
        d = te[k]
        h, v, r = gc["threshold_half"]["test"][k], gc["threshold_chosen"]["test"][k], gr["threshold_half"]["test"][k]  # fmt: skip
        rows.append(
            f"{LABEL[k]} & {d['defects']} & {d['misses']} & {p1(d['found_top1'])} & {p1(d['found_top3'])} & "
            f"{d['miss_flag_distance_median']:.1f} & {h['false_negatives']} & {v['false_negatives']} & "
            f"{r['false_negatives']} & {h['auc']:.2f} \\\\"
        )  # fmt: skip
    tot = sum(te[k]["defects"] for k in ORDER)
    miss = sum(te[k]["misses"] for k in ORDER)
    h, v, r = gc["threshold_half"]["test"]["all defected"], gc["threshold_chosen"]["test"]["all defected"], gr["threshold_half"]["test"]["all defected"]  # fmt: skip
    rows.append(
        f"All defected & {tot} & {miss} & {p1(1 - miss / tot)} & "
        f"{p1(sum(te[k]['found_top3'] * te[k]['defects'] for k in ORDER) / tot)} & & "
        f"{h['false_negatives']} & {v['false_negatives']} & {r['false_negatives']} & {h['auc']:.2f} \\\\"
    )  # fmt: skip
    c = gc["threshold_half"]["test"]["defect-free"]
    cv = gc["threshold_chosen"]["test"]["defect-free"]
    cr = gr["threshold_half"]["test"]["defect-free"]
    rows.append("\\addlinespace")
    rows.append(
        f"Defect-free & {c['glasses']} & & & & & {c['false_positives']} & {cv['false_positives']} & "
        f"{cr['false_positives']} & \\\\"
    )  # fmt: skip
    return (
        "% written by make_v5_numbers.py\n\\begin{table}[t]\n\\centering\n"
        "\\caption{False negatives and false positives of the chosen finder on the test set. "
        "\\emph{Locating} (type given): misses are defects not found (false negatives); top 3: found "
        "when the three highest-ranked atoms may be checked; distance: median distance of a wrong "
        "flag from the defect, in $\\sigma$. \\emph{Glass} (type not given): a glass is called "
        "defective when $S=\\max_i(1-P_{i0})\\ge\\tau$. For defected glasses the columns count false "
        "negatives (glasses not called defective), for defect-free glasses false positives (glasses "
        "called defective). $\\tau=0.5$ with calibrated and raw probabilities, and $\\tau=\\pd{glass-cal-tau}$ "
        "chosen on validation (calibrated). AUC: area under the ROC curve against the defect-free glasses "
        "(threshold-free).}\n"
        "\\label{tab:errors}\n\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
        "\\begin{tabular}{@{}lrrrrrrrrr@{}}\n\\toprule\n"
        " & & \\multicolumn{4}{c}{Locating one defect} & \\multicolumn{4}{c}{Is the glass defective?} \\\\\n"
        "\\cmidrule(lr){3-6}\\cmidrule(l){7-10}\n"
        " & & & Found & Top 3 & Dist. & \\multicolumn{3}{c}{Errors at $\\tau$} & \\\\\n"
        "\\cmidrule(lr){7-9}\n"
        "Glasses & $n$ & Misses & (\\%) & (\\%) & ($\\sigma$) & 0.5 & \\pd{glass-cal-tau} & 0.5 raw & AUC \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )


def main() -> None:
    num: dict[str, str] = {}
    sel = None
    if (SEL / "selection.json").exists() and "families" in json.loads((SEL / "selection.json").read_text()):  # fmt: skip
        sel = json.loads((SEL / "selection.json").read_text())
        (ROOT / "paper/v5_table_selection.tex").write_text(selection_table(sel, num))
    (ROOT / "paper/v5_table_found.tex").write_text(found_table(sel, num))
    splits = (ROOT / "paper/fr_table_splits.tex").read_text()
    old = "The finder of the main results on training, validation and test defects"
    assert old in splits
    splits = splits.replace(
        "% written by make_final_numbers.py",
        "% fr_table_splits.tex with its caption for idl_project_v5.tex (make_v5_numbers.py)",
    )
    (ROOT / "paper/v5_table_splits.tex").write_text(
        splits.replace(
            old,
            "The EGNN finder (from the denoiser, 60,000 updates) on training, validation and test defects",
        )
    )
    chosen = ERR / chosen_dir(sel)
    if (chosen / "errors.json").exists():
        err = json.loads((chosen / "errors.json").read_text())
        error_numbers(err, num)
        (ROOT / "paper/v5_table_errors.tex").write_text(errors_table(err))
    if (ERR / "egnn_from_denoiser/errors.json").exists():
        error_numbers(
            json.loads((ERR / "egnn_from_denoiser/errors.json").read_text()), num, "egnn-"
        )
    if (ERR / "symmetry.json").exists():
        sym = json.loads((ERR / "symmetry.json").read_text())
        num["sym-finder"] = power10(sym["worst"]["finder"])
        num["sym-den"] = power10(sym["worst"]["denoiser"])
        num["sym-same-flag"] = pct(sym["same_flagged_atom"])
        for name, o in sym.get("other_finders", {}).items():
            key = (
                "tr"
                if name.startswith("transformer")
                else "cnn"
                if name.startswith("cnn")
                else name
            )
            num[f"sym-{key}"] = power10(o["max_abs_change"])
            num[f"sym-{key}-same-flag"] = pct(o["same_flagged_atom"])
        num["sym-glasses"] = str(sym["glasses"])
    lines = [f"\\pdset{{{k}}}{{{v}}}" for k, v in sorted(num.items())]
    (ROOT / "paper/v5_numbers.tex").write_text(
        "% written by make_v5_numbers.py\n" + "\n".join(lines) + "\n"
    )
    print("numbers:", len(num))


if __name__ == "__main__":
    main()
