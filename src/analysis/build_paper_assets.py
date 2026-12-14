"""Bangun angka & grafik untuk laporan IEEE (report/typst/main.typ) langsung dari hasil resmi.

Semua angka di tabel laporan dibaca dari ``report/typst/assets/paper_stats.json`` yang
dihasilkan script ini, sehingga tidak ada nilai yang disalin manual.

Jalankan dari root repositori:
    python src/analysis/build_paper_assets.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from paths import DATA_CSV, RESULTS_MAIN, RESULTS_TUNING, ROOT  # noqa: E402

OUT = ROOT / "report" / "typst" / "assets"
METHODS = {"gwo": "GWO", "sa": "SA", "bpso": "BPSO", "ga": "GA", "gwo_sa": "GWO+SA"}
CLASSIFIERS = ("KNN", "RF")
METRICS = ["f1", "precision", "recall", "roc_auc", "n_features", "seconds", "best_fitness"]
DIGITS = {"f1": 4, "precision": 4, "recall": 4, "roc_auc": 4, "n_features": 2, "seconds": 1, "best_fitness": 4}
HIGHER_BETTER = {"f1": True, "precision": True, "recall": True, "roc_auc": True, "n_features": False}
# Palet kategoris tervalidasi (skill dataviz) + bentuk penanda sebagai pengode kedua (cetak hitam-putih).
COLORS = dict(zip(METHODS.values(), ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
MARKERS = dict(zip(METHODS.values(), ["o", "s", "^", "D", "v"]))


def fmt(x: float, d: int) -> str:
    """Format angka gaya Indonesia (koma desimal)."""
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def dfmt(x: float) -> str:
    """Selisih kecil: tampilkan 5 desimal agar tidak muncul '-0,0000'."""
    return fmt(x, 5) if abs(x) < 1e-4 else fmt(x, 4)


def label(m: str) -> str:
    return m.replace("+", "–")


def pfmt(p: float) -> str:
    return "< 0,001" if p < 0.001 else fmt(p, 3)


def load_folds() -> pd.DataFrame:
    parts = []
    for slug, label in METHODS.items():
        d = pd.read_csv(RESULTS_MAIN / f"results_{slug}_folds.csv", dtype={"selected_mask": str})
        d["classifier"] = d["classifier"].str.upper()
        d["method"] = label
        d["selected_mask"] = d["selected_mask"].str.zfill(56)
        assert len(d) == 18, slug
        assert d["selected_mask"].str.count("1").eq(d["n_features"]).all(), slug
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def summarise(folds: pd.DataFrame) -> dict:
    per_seed = folds.groupby(["classifier", "method", "seed"])[METRICS].mean()
    agg = per_seed.groupby(level=["classifier", "method"]).agg(["mean", "std"])
    main: dict = {}
    for clf in CLASSIFIERS:
        main[clf] = {}
        for m in METHODS.values():
            row = {}
            for met in METRICS:
                mu, sd = agg.loc[(clf, m), (met, "mean")], agg.loc[(clf, m), (met, "std")]
                row[met] = {"mean": mu, "std": sd, "txt": f"{fmt(mu, DIGITS[met])} ± {fmt(sd, DIGITS[met])}",
                            "m": fmt(mu, DIGITS[met])}
            main[clf][m] = row
    best = {clf: {met: (max if hb else min)(METHODS.values(), key=lambda m: main[clf][m][met]["mean"])
                  for met, hb in HIGHER_BETTER.items()} for clf in CLASSIFIERS}
    order = {clf: sorted(METHODS.values(), key=lambda m: -main[clf][m]["f1"]["mean"]) for clf in CLASSIFIERS}
    return {"main": main, "best": best, "f1_order": order}


def check_against_json(main: dict) -> None:
    """Pastikan agregasi ulang identik dengan *_summary.json resmi."""
    for slug, label in METHODS.items():
        j = json.loads((RESULTS_MAIN / f"results_{slug}_summary.json").read_text(encoding="utf-8"))
        for clf in CLASSIFIERS:
            block = j["classifiers"][clf] if "classifiers" in j else (j["results"].get(clf) or j["results"][clf.lower()])
            for met in ["f1", "precision", "recall", "roc_auc", "n_features", "seconds"]:
                assert abs(block[met]["mean"] - main[clf][label][met]["mean"]) < 1e-9, (slug, clf, met)
                assert abs(block[met]["std"] - main[clf][label][met]["std"]) < 1e-9, (slug, clf, met)


def statistics(folds: pd.DataFrame) -> dict:
    k, n = len(METHODS), 9
    cd = 2.728 * np.sqrt(k * (k + 1) / (6 * n))  # Nemenyi, alpha = 0,05, k = 5
    out = {"nemenyi_cd": fmt(cd, 2), "friedman": {}, "wilcoxon": {}}
    for clf in CLASSIFIERS:
        out["friedman"][clf] = {}
        for met in ["f1", "roc_auc", "n_features"]:
            piv = folds[folds.classifier == clf].pivot_table(index=["seed", "outer_fold"], columns="method", values=met)
            fr = stats.friedmanchisquare(*[piv[m] for m in METHODS.values()])
            ranks = piv.rank(axis=1, ascending=not HIGHER_BETTER[met]).mean()
            out["friedman"][clf][met] = {"chi2": fmt(fr.statistic, 2), "p": pfmt(fr.pvalue), "p_raw": fr.pvalue,
                                        "ranks": {m: fmt(ranks[m], 2) for m in METHODS.values()}}
        piv = folds[folds.classifier == clf].pivot_table(index=["seed", "outer_fold"], columns="method", values="f1")
        pairs = {}
        for a, b in [("GWO", "SA"), ("GWO", "BPSO"), ("GWO", "GA"), ("GWO+SA", "GWO"), ("GWO+SA", "SA"),
                     ("GWO+SA", "BPSO"), ("GWO+SA", "GA")]:
            diff = piv[a] - piv[b]
            pairs[f"{a} vs {b}"] = {"a": a, "b": b, "delta": dfmt(diff.mean()), "wins": int((diff > 0).sum()),
                                    "p": pfmt(stats.wilcoxon(piv[a], piv[b]).pvalue)}
        out["wilcoxon"][clf] = pairs
    return out


def generalisation(folds: pd.DataFrame) -> dict:
    f = folds.copy()
    f["inner_f1"] = 1 - (f["best_fitness"] - 0.01 * f["n_features"] / 56) / 0.99
    g = f.groupby(["classifier", "method"])[["inner_f1", "f1"]].mean()
    return {clf: {m: {"inner": fmt(g.loc[(clf, m), "inner_f1"], 4), "test": fmt(g.loc[(clf, m), "f1"], 4),
                      "gap": fmt(g.loc[(clf, m), "inner_f1"] - g.loc[(clf, m), "f1"], 4)}
                  for m in METHODS.values()} for clf in CLASSIFIERS}


def hybrid_phase() -> tuple[dict, pd.DataFrame]:
    c = pd.read_csv(RESULTS_MAIN / "results_gwo_sa_convergence.csv")
    c["classifier"] = c["classifier"].str.upper()
    assert c.groupby(["classifier", "seed", "outer_fold"]).size().eq(100).all()
    piv = c.pivot_table(index=["classifier", "seed", "outer_fold"], columns="eval", values="best_fitness")
    gain = piv[75] - piv[100]
    out = {clf: {"improved": int((gain.loc[clf] > 1e-12).sum()), "mean_gain": fmt(gain.loc[clf].mean(), 4),
                 "max_gain": fmt(gain.loc[clf].max(), 4)} for clf in CLASSIFIERS}
    return out, c


def feature_frequency(folds: pd.DataFrame) -> dict:
    cols = [c for c in pd.read_csv(DATA_CSV, nrows=0).columns if c != "Churn"]
    out = {}
    for clf in CLASSIFIERS:
        masks = folds.loc[folds.classifier == clf, "selected_mask"]
        bits = np.array([[int(b) for b in m] for m in masks])
        freq = pd.Series(bits.sum(axis=0), index=cols).sort_values(ascending=False, kind="stable")
        out[clf] = {"n": int(len(masks)), "top": [[name, int(v)] for name, v in freq.head(12).items()],
                    "never": [name for name, v in freq.items() if v == 0]}
    return out


def stability(folds: pd.DataFrame) -> dict:
    """Rata-rata indeks Jaccard antar 9 mask (3 seed x 3 fold) per metode."""
    out = {}
    for (clf, m), d in folds.groupby(["classifier", "method"]):
        b = np.array([[c == "1" for c in s] for s in d["selected_mask"]])
        jac = [(b[i] & b[j]).sum() / (b[i] | b[j]).sum() for i in range(len(b)) for j in range(i + 1, len(b))]
        out.setdefault(clf, {})[m] = fmt(float(np.mean(jac)), 2)
    return out


def ranges(main: dict) -> dict:
    out = {}
    for clf in CLASSIFIERS:
        out[clf] = {}
        for met in ["f1", "precision", "recall", "roc_auc"]:
            vals = [main[clf][m][met]["mean"] for m in METHODS.values()]
            out[clf][met] = {"min": fmt(min(vals), 4), "max": fmt(max(vals), 4)}
    return out


def tuning() -> dict:
    out = {}
    for key, run in [("ga", "ga_pm_v1_official/results_ga_tuning_summary.json"),
                     ("gwo_sa", "gwo_sa_t0_v1_official/results_gwo_sa_tuning_summary.json")]:
        j = json.loads((RESULTS_TUNING / run).read_text(encoding="utf-8"))
        block = {"chosen": j["chosen_counts"], "delta": {}}
        for clf in CLASSIFIERS:
            b, t = j["baseline"]["classifiers"][clf], j["tuned"]["classifiers"][clf]
            block[clf] = {v: {"f1": f"{fmt(x['f1']['mean'], 4)} ± {fmt(x['f1']['std'], 4)}",
                              "auc": fmt(x["roc_auc"]["mean"], 4), "feat": fmt(x["n_features"]["mean"], 2)}
                          for v, x in (("baseline", b), ("tuned", t))}
            block["delta"][clf] = dfmt(j["paired_delta_f1"][clf]["mean"])
        out[key] = block
    g = pd.read_csv(RESULTS_TUNING / "results_gwo_tuning_comparison.csv")
    out["gwo_pop"] = {f"{r.classifier}|{r.configuration}": {
        "f1": f"{fmt(r.f1_mean, 4)} ± {fmt(r.f1_sd, 4)}", "auc": fmt(r.roc_auc_mean, 4),
        "feat": fmt(r.n_features_mean, 2), "fit": fmt(r.fitness_mean, 4)} for r in g.itertuples()}
    return out


def environment() -> dict:
    env = {}
    for slug, label in METHODS.items():
        j = json.loads((RESULTS_MAIN / f"results_{slug}_summary.json").read_text(encoding="utf-8"))
        if "system_info" in j:
            s = j["system_info"]
            env[label] = {"cpu": s["processor"], "cores": s["cpu_count"], "python": s["python_version"]}
        elif "environment" in j:
            s = j["environment"]
            env[label] = {"cpu": s["cpu"], "cores": s["logical_cores"], "python": s["python"]}
        else:
            s = j["platform"]
            env[label] = {"cpu": s["processor"] or s["machine"], "cores": s["cpu_count"], "python": s["python"]}
    return env


def baseline(folds: pd.DataFrame) -> dict:
    """Pembanding semua 56 fitur, dipasangkan per (seed, fold) dengan tiap metode."""
    base = pd.read_csv(RESULTS_MAIN / "results_baseline_folds.csv")
    base["classifier"] = base["classifier"].str.upper()
    assert len(base) == 18 and base["n_features"].eq(56).all()
    out = {}
    for clf in CLASSIFIERS:
        b = base[base.classifier == clf].set_index(["seed", "outer_fold"]).sort_index()
        per_seed = b.groupby(level="seed")[METRICS].mean()
        row = {}
        for met in METRICS:
            mu, sd = per_seed[met].mean(), per_seed[met].std()
            row[met] = {"mean": mu, "std": sd, "txt": f"{fmt(mu, DIGITS[met])} ± {fmt(sd, DIGITS[met])}",
                        "m": fmt(mu, DIGITS[met])}
        row["vs"] = {}
        for m in METHODS.values():
            d = folds[(folds.classifier == clf) & (folds.method == m)].set_index(["seed", "outer_fold"]).sort_index()
            assert d.index.equals(b.index)
            row["vs"][m] = {met: {"delta": dfmt((d[met] - b[met]).mean()), "wins": int((d[met] > b[met]).sum()),
                                  "p": pfmt(stats.wilcoxon(d[met], b[met]).pvalue)} for met in ["f1", "roc_auc"]}
        out[clf] = row
    return out


def trivial_f1() -> dict:
    """F1 churn tebakan tanpa model, dari proporsi kelas."""
    rate = float(pd.read_csv(DATA_CSV, usecols=["Churn"])["Churn"].mean())
    return {"all_churn": fmt(2 * rate / (1 + rate), 3), "random": fmt(rate, 3)}


# ------------------------------------------------------------------ grafik
def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
        "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7.5,
        "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#555555", "axes.linewidth": 0.6, "xtick.color": "#333333", "ytick.color": "#333333",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "grid.color": "#e3e3e3", "grid.linewidth": 0.6,
        "svg.fonttype": "path", "figure.dpi": 150,
    })


def fig_f1(folds: pd.DataFrame, summary: dict) -> None:
    per_seed = folds.groupby(["classifier", "method", "seed"])["f1"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.05), layout="constrained")
    for ax, clf in zip(axes, CLASSIFIERS):
        order = summary["f1_order"][clf][::-1]
        for y, m in enumerate(order):
            pts = per_seed.loc[(clf, m)].to_numpy()
            mu = summary["main"][clf][m]["f1"]["mean"]
            sd = summary["main"][clf][m]["f1"]["std"]
            ax.plot([mu - sd, mu + sd], [y, y], color="#666666", lw=1.0, zorder=1)
            ax.scatter(pts, [y] * len(pts), s=9, facecolor="white", edgecolor=COLORS[m], lw=0.8, zorder=2)
            ax.scatter([mu], [y], s=26, marker=MARKERS[m], color=COLORS[m], edgecolor="white", lw=0.6, zorder=3)
        ax.set_yticks(range(len(order)), [label(m) for m in order])
        ax.set_title(clf, loc="left", fontweight="bold")
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v, 3)))
        ax.locator_params(axis="x", nbins=4)
    fig.supxlabel("F1 kelas churn pada fold uji luar", fontsize=8)
    fig.savefig(OUT / "fig_f1_methods.svg")
    plt.close(fig)


def fig_convergence(conv: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.85), layout="constrained", sharex=True)
    for ax, clf in zip(axes, CLASSIFIERS):
        d = conv[conv.classifier == clf]
        piv = d.pivot_table(index="eval", columns=["seed", "outer_fold"], values="best_fitness")
        rel = piv - piv.loc[100]  # selisih terhadap fitness akhir tiap fold
        for col in rel.columns:
            ax.plot(rel.index, rel[col], color="#257de0", alpha=0.18, lw=0.7)
        ax.plot(rel.index, rel.mean(axis=1), color="#1757ac", lw=1.6)
        ax.axvline(75.5, color="#444444", lw=0.8, ls=(0, (3, 2)))
        top = float(rel.loc[10:].max().max())
        ax.set_ylim(-0.04 * top, top * 1.22)
        ax.text(38, top * 1.2, "GWO", ha="center", va="top", fontsize=7, color="#333333")
        ax.text(88, top * 1.2, "SA", ha="center", va="top", fontsize=7, color="#333333")
        ax.set_title(clf, loc="left", fontweight="bold")
        ax.set_xlim(1, 100)
        ax.set_xticks([1, 25, 50, 75, 100])
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt(v, 3)))
        ax.locator_params(axis="y", nbins=4)
    axes[0].set_ylabel("Fitness terbaik − akhir", fontsize=7.5)
    fig.supxlabel("Evaluasi fitness ke-", fontsize=8)
    fig.savefig(OUT / "fig_gwo_sa_convergence.svg")
    plt.close(fig)


def fig_features(freq: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.35), layout="constrained")
    for ax, clf in zip(axes, CLASSIFIERS):
        top = freq[clf]["top"][:10][::-1]
        names, vals = [n for n, _ in top], [v for _, v in top]
        ax.barh(names, vals, color="#257de0", height=0.62)
        for y, v in enumerate(vals):
            ax.text(v + 0.6, y, str(v), va="center", fontsize=6.5, color="#333333")
        ax.set_xlim(0, 50)
        ax.axvline(freq[clf]["n"], color="#888888", lw=0.6, ls=(0, (2, 2)))
        ax.set_title(f"{clf} (n = {freq[clf]['n']})", loc="left", fontweight="bold")
        ax.tick_params(axis="y", length=0, labelsize=6.3)
        ax.set_xticks([0, 15, 30, 45])
    fig.supxlabel("Jumlah mask yang memilih fitur (dari 45)", fontsize=8)
    fig.savefig(OUT / "fig_feature_frequency.svg")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    folds = load_folds()
    summary = summarise(folds)
    check_against_json(summary["main"])
    phase, conv = hybrid_phase()
    freq = feature_frequency(folds)
    payload = {
        **summary,
        "stats": statistics(folds),
        "generalisation": generalisation(folds),
        "hybrid_phase": phase,
        "features": freq,
        "stability": stability(folds),
        "ranges": ranges(summary["main"]),
        "tuning": tuning(),
        "environment": environment(),
        "baseline": baseline(folds),
        "trivial": trivial_f1(),
        "class_counts": {str(k): int(v) for k, v in pd.read_csv(DATA_CSV, usecols=["Churn"])["Churn"].value_counts().items()},
    }
    (OUT / "paper_stats.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=float),
                                          encoding="utf-8")
    style()
    fig_f1(folds, summary)
    fig_convergence(conv)
    fig_features(freq)
    print("Aset laporan ditulis ke", OUT)


if __name__ == "__main__":
    main()
