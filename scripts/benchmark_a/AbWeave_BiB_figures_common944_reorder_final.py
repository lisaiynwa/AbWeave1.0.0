#!/usr/bin/env python3
"""Plot the two seven-method CDR sequence benchmarks from their original tables.

The benchmark uses Python 3.10+, NumPy, pandas, Matplotlib and Pillow.
The assemble command for existing PDF/SVG pages additionally uses PyMuPDF.
Examples:
  python AbWeave_BiB_figures.py benchmark --check-only
  python AbWeave_BiB_figures.py benchmark --out figures/Fig2
  python AbWeave_BiB_figures.py recovery --out figures/FigS1
  python AbWeave_BiB_figures.py assemble first.pdf second.svg --columns 1 --out figures/fig5

The main figure plots recovery, diversity, the number of distinct six-CDR
sequences per 100 draws and p-AbNatiV2. The recovery figure plots mean and
best-of-100 recovery and six loop-specific means. If target_metrics.csv is
available, it also plots the empirical distribution of target-level diversity.
Both commands write vector PDF/SVG and 1200 dpi RGB PNG/LZW TIFF.
"""

from __future__ import annotations

import argparse
import math
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/data/lis/xabgen_v2/outputs/benchmark_A")
MODELS = ("AbWeave", "AntiBMPNN", "AntiFold", "DiffAb", "ProteinMPNN-Ab",
          "ProteinMPNN-AbAg", "dyMEAN")
COLORS = ("#0072B2", "#B57900", "#00875D", "#B05889", "#BF5400", "#3689AC", "#7559A5")
MARKERS = ("o", "s", "^", "D", "v", "P", "X")
REGIONS = ("HCDR1", "HCDR2", "HCDR3", "LCDR1", "LCDR2", "LCDR3")
AAR = "mean_all_cdr_aar"
DIV = "pairwise_diversity"
UNIQUE = "unique_rate"
BEST = "best100_all_cdr_aar"
REGIONAL_AAR = tuple(f"mean_{name}_aar" for name in REGIONS)
WHOLE = "delta_pAbNatiV_HL"
REGIONAL = tuple(f"delta_pAbNatiV_{name}" for name in REGIONS)
CI = ("mean", "ci95_low", "ci95_high")
N_TARGETS = 944
N_DRAWS = 100
NAT_PATH = Path("results_common944/naturalness_model_summary_long.csv")
DPI = 1200
POINTS_PER_MM = 72 / 25.4


def read_metric(frame, name, source, *, full_cohort=False, prefix=""):
    """Accept native long tables, the pasted A/A2 export, or original wide means and CIs."""
    if "model" not in frame:
        raise ValueError(f"{source}: no 'model' column.")
    if "metric" in frame:
        part = frame.loc[frame["metric"].eq(name)].copy()
        if prefix and "source" in part and frame["source"].eq(prefix).any():
            part = part.loc[part["source"].eq(prefix)].copy()
        part = part.rename(columns={"ci_low": "ci95_low", "ci_high": "ci95_high"})
    else:
        part = frame.copy()
        for col, choices in {
            "mean": [name], "ci95_low": [name + "_ci95_low", name + "_low"],
            "ci95_high": [name + "_ci95_high", name + "_high"],
        }.items():
            found = next((key for key in choices if key in part), None)
            if found is None:
                raise ValueError(f"{source}: missing {choices[0]}; use the source summary table.")
            part[col] = part[found]
    if part.empty or not set(CI).issubset(part):
        raise ValueError(f"{source}: need '{name}' and mean/ci95_low/ci95_high.")
    if part["model"].duplicated().any() or set(part["model"]) != set(MODELS):
        raise ValueError(f"{source}: '{name}' needs one row per benchmark method. "
                         f"Found {part['model'].tolist()}")
    part = part.set_index("model").loc[list(MODELS)].copy()
    values = part.loc[:, list(CI)].apply(pd.to_numeric, errors="raise").astype(float)
    if not np.isfinite(values).all().all() or (values.ci95_low > values.ci95_high).any():
        raise ValueError(f"{source}: non-finite estimate or invalid interval for '{name}'.")
    if name in (AAR, BEST, DIV, UNIQUE, *REGIONAL_AAR) and ((values < 0) | (values > 1)).any().any():
        raise ValueError(f"{source}: out-of-range recovery or diversity in '{name}'.")

    count_col = next((c for c in ("n_common_targets", "n_targets")
                      if c in part and part[c].notna().any()), None)
    count = pd.NA
    origin = "not recorded"
    if count_col:
        counts = pd.to_numeric(part[count_col], errors="raise")
        if (counts.isna().any() or counts.nunique() != 1 or
                not (1 <= counts.iloc[0] <= N_TARGETS) or not float(counts.iloc[0]).is_integer()):
            raise ValueError(f"{source}: '{name}' has inconsistent target counts: {counts.tolist()}")
        count = int(counts.iloc[0])
        origin = count_col
        if count != N_TARGETS:
            raise ValueError(f"{source}: '{name}' reports n={count}; expected {N_TARGETS} for Benchmark A.")
    else:
        raise ValueError(f"{source}: {name} lacks an explicit target count.")

    values.insert(0, "metric", name)
    values["n_targets"] = count
    values["count_source"] = origin
    if "min_valid_candidates" in part:
        values["min_valid_candidates"] = pd.to_numeric(part["min_valid_candidates"], errors="raise")
    return values.reset_index()


def sequence_summary_path(args):
    return (args.combined_summary or args.benchmark_a_summary
            or args.benchmark_root / "results_common944/model_summary_long.csv").expanduser().resolve()


def load_metrics(path, names, source):
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{source}: {path}. Supply the corresponding summary CSV path.")
    frame = pd.read_csv(path)
    rows = []
    for name in names:
        part = read_metric(frame, name, source, full_cohort=name in (AAR, BEST, DIV, UNIQUE),
                           prefix=source)
        part["source_file"] = str(path)
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def load_benchmark(args):
    sequence = load_metrics(sequence_summary_path(args), (AAR, DIV, UNIQUE), "BenchmarkA")
    naturalness = load_metrics(args.naturalness_summary or args.benchmark_root / NAT_PATH,
                               (WHOLE, *REGIONAL), "p-AbNatiV2")
    table = pd.concat((sequence, naturalness), ignore_index=True)
    table["panel"] = table.metric.map({AAR: "a", DIV: "a,d", WHOLE: "d", UNIQUE: "b",
                                       **dict.fromkeys(REGIONAL, "c")})
    return add_plot_columns(table)


def add_plot_columns(table):
    table = table.copy()
    # The input unique_rate is the fraction of 100 draws. Multiplication applies
    # to each endpoint of its published interval as well as its mean.
    scale = np.where(table.metric.eq(UNIQUE), N_DRAWS, 1)
    for key in CI:
        table["plot_" + key] = table[key] * scale
    table["plot_unit"] = np.select(
        [table.metric.eq(UNIQUE), table.metric.isin((WHOLE, *REGIONAL))],
        ["distinct six-CDR sequences per 100 draws", "score difference (candidate minus native)"],
        default="fraction",
    )
    return table


def metric_rows(table, name):
    return table.loc[table.metric.eq(name)].set_index("model").loc[list(MODELS)]


def read_target_diversity(path, summary):
    # Schema from 03_evaluate_benchmark_a.py, one record per model and target.
    data = pd.read_csv(path, dtype={"model": str, "sample_id": str}, keep_default_na=False)
    needed = {"model", "sample_id", "n_candidates", DIV}
    if not needed.issubset(data):
        raise ValueError(f"{path}: missing target columns {sorted(needed - set(data))}.")
    if set(data.model) != set(MODELS):
        raise ValueError(f"{path}: expected all seven methods, found {sorted(set(data.model))}.")
    if data.sample_id.str.strip().eq("").any() or data.duplicated(["model", "sample_id"]).any():
        raise ValueError(f"{path}: empty sample ID or duplicate model/target.")
    if not pd.to_numeric(data.n_candidates, errors="raise").eq(N_DRAWS).all():
        raise ValueError(f"{path}: each model/target must have {N_DRAWS} candidate draws.")
    ids = set(data.loc[data.model.eq(MODELS[0]), "sample_id"])
    if len(ids) != N_TARGETS or any(set(g.sample_id) != ids for _, g in data.groupby("model")):
        raise ValueError(f"{path}: the seven methods must share the same {N_TARGETS} target IDs.")
    data[DIV] = pd.to_numeric(data[DIV], errors="raise")
    if not data[DIV].between(0, 1).all():
        raise ValueError(f"{path}: non-finite or out-of-range target diversity.")
    # Cross-check available columns, including AntiFold, against this run's summary.
    for metric in summary.metric.unique():
        if metric not in data:
            continue
        numeric = pd.to_numeric(data[metric].replace("", np.nan), errors="raise")
        actual = numeric.groupby(data.model).mean().reindex(MODELS)
        reported = metric_rows(summary, metric)["mean"]
        agree = np.isclose(actual, reported, rtol=0, atol=0.00005)
        if not agree.all():
            raise ValueError(f"{path}: target means for {metric} disagree with the summary for "
                             f"{reported.index[~agree].tolist()}. Use files from the same benchmark run.")
    out = data[["model", "sample_id", "n_candidates", DIV]].rename(columns={DIV: "value"}).copy()
    out["source_file"] = str(path.resolve())
    return out


def load_recovery(args):
    summary_path = sequence_summary_path(args)
    if args.target_metrics is not None:
        target_path = args.target_metrics.expanduser().resolve()
        if not target_path.is_file():
            raise FileNotFoundError(f"Requested target table does not exist: {target_path}")
    else:
        target_path = summary_path.with_name("target_metrics.csv")
    metrics = [AAR, BEST, *REGIONAL_AAR]
    if target_path.is_file():
        metrics.append(DIV)
    table = add_plot_columns(load_metrics(summary_path, metrics, "BenchmarkA"))
    table["panel"] = table.metric.map({AAR: "a", BEST: "a", DIV: "c",
                                       **dict.fromkeys(REGIONAL_AAR, "b")})
    if (metric_rows(table, BEST)["mean"] + 1e-12 < metric_rows(table, AAR)["mean"]).any():
        raise ValueError("Mean best-of-100 recovery is below mean recovery. Check the source table.")
    targets = read_target_diversity(target_path, table) if target_path.is_file() else None
    return table, targets


def count_text(table):
    fields = ["metric", "n_targets", "count_source"]
    if "min_valid_candidates" in table:
        fields.append("min_valid_candidates")
    return table[fields].drop_duplicates().to_string(index=False, na_rep="not recorded")


def bench_notes(table):
    ab = table.loc[table.model.eq("AbWeave")].set_index("metric")
    n = ab.at[WHOLE, "n_targets"]
    nat_n = str(int(n)) if pd.notna(n) else "not recorded in the evaluator summary"
    return (
        "CDR sequence recovery, diversity and repertoire nativeness.\n"
        "(A) Mean all-CDR amino-acid recovery (AAR, x) and normalized pairwise CDR Hamming "
        "distance (y). Within each target, diversity averages distances among the 100 draws.\n"
        "(B) Mean number of distinct concatenated six-CDR sequences per target in 100 draws. "
        "The point and both interval limits are 100 times the corresponding unique_rate values.\n"
        "(C) Candidate-minus-native p-AbNatiV2 means for each CDR. "
        "Cell labels are rounded to two decimals. All regional intervals are in the source data.\n"
        "(D) Normalized pairwise diversity (x) and mean candidate-minus-native heavy–light "
        "p-AbNatiV2 score (y). Each point combines model-level marginal estimates. "
        f"All panels use the audited common set of {N_TARGETS} targets. The whole-pair evaluator target count is {nat_n}. "
        "The horizontal reference line marks zero score change.\n"
        "The observational unit is the target complex. Error bars show the marginal 95% target-level "
        "bootstrap intervals from the audited summaries. The separate axis intervals in "
        "(A) and (D) describe model means. Sequence metrics use 100 draws per model and target; p-AbNatiV2 uses the original scoring protocol with at least 95 valid candidates per target and method.\n\n"
        + count_text(table) + "\n\nAlt text: Seven methods are compared. AbWeave has mean all-CDR "
        f"recovery {ab.at[AAR, 'mean']:.3f}, pairwise diversity {ab.at[DIV, 'mean']:.3f} and "
        f"{ab.at[UNIQUE, 'plot_mean']:.2f} distinct sequences per 100 draws. Its whole-pair "
        f"p-AbNatiV2 score changes by {ab.at[WHOLE, 'mean']:+.4f} relative to native.\n"
    )


def recovery_notes(table, targets):
    mean = metric_rows(table, AAR)["mean"]
    best = metric_rows(table, BEST)["mean"]
    parts = [
        "All-CDR and loop-specific sequence recovery in the seven-method external benchmark.",
        "(A) Mean all-CDR amino-acid recovery (AAR) and mean best-of-100 AAR with marginal 95% "
        "target-level bootstrap intervals from the original table. The best score is the maximum "
        "across each target's 100 candidates, followed by averaging across targets.",
        "(B) Mean AAR for each of the six CDRs. All cells use the same 0–1 scale.",
    ]
    if targets is not None:
        parts.append("(C) Distribution across the 944 shared targets of each target's mean normalized "
                     "pairwise CDR Hamming distance. Boxes span the first to third quartiles, lines "
                     "mark medians, and whiskers end at the most extreme observations within 1.5 "
                     "interquartile ranges of the box. Points beyond the whiskers are shown.")
    parts.extend(["The observational unit is the target complex.\n", count_text(table),
                  "\nAlt text: Seven methods are compared. AbWeave has mean recovery "
                  f"{mean['AbWeave']:.3f} and best-of-100 recovery {best['AbWeave']:.3f}. "
                  f"DiffAb has corresponding values of {mean['DiffAb']:.3f} and {best['DiffAb']:.3f}."])
    return "\n".join(parts) + "\n"


def new_figure(height_mm):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
                         "axes.linewidth": 0.65, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "pdf.fonttype": 42, "svg.fonttype": "path", "figure.facecolor": "white"})
    return plt.figure(figsize=(178 / 25.4, height_mm / 25.4), layout="constrained")


def style_panel(ax, title):
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold", pad=6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.6, width=0.6)
    ax.set_axisbelow(True)


def method_rows(ax):
    ax.set_yticks(np.arange(len(MODELS)), MODELS)
    ax.set_ylim(len(MODELS) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.get_yticklabels()[0].set_fontweight("bold")


def scatter_means(ax, x_rows, y_rows):
    for i, (model, color, marker) in enumerate(zip(MODELS, COLORS, MARKERS)):
        x, y = x_rows.loc[model], y_rows.loc[model]
        ax.hlines(y["mean"], x.ci95_low, x.ci95_high, color=color, lw=1.1)
        ax.vlines(x["mean"], y.ci95_low, y.ci95_high, color=color, lw=1.1)
        ax.plot([x.ci95_low, x.ci95_high], [y["mean"]] * 2, ls="none", marker="|",
                markersize=3.1, markeredgewidth=0.7, color=color)
        ax.plot([x["mean"]] * 2, [y.ci95_low, y.ci95_high], ls="none", marker="_",
                markersize=3.1, markeredgewidth=0.7, color=color)
        ax.scatter(x["mean"], y["mean"], s=42 if i == 0 else 30, marker=marker,
                   color=color, edgecolor="#262626", lw=0.5, zorder=3)
    ax.grid(lw=0.4, color="#dddddd")
    ax.margins(x=0.10, y=0.14)


def heatmap(fig, ax, table, metrics, *, differences):
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.ticker import MaxNLocator

    matrix = np.column_stack([metric_rows(table, key)["mean"] for key in metrics])
    if differences:
        colors = ["#2166AC", "#F7F7F7", "#B35806"]
        span = max(float(np.abs(matrix).max()), 0.01)
        norm = Normalize(-span, span)
        label = "Δ p-AbNatiV2 score (candidate − native)"
    else:
        colors = ["#F7FBFF", "#8AB9DC", "#24527A"]
        norm = Normalize(0, 1)
        label = "Mean amino-acid recovery"
    palette = LinearSegmentedColormap.from_list("panel_colors", colors)
    column_edges = np.arange(len(metrics) + 1) - 0.5
    row_edges = np.arange(len(MODELS) + 1) - 0.5
    mesh = ax.pcolormesh(column_edges, row_edges, matrix, cmap=palette, norm=norm,
                         edgecolors="white", linewidth=0.35)
    ax.set_xlim(column_edges[0], column_edges[-1])
    ax.set_xticks(np.arange(len(metrics)), ("H1", "H2", "H3", "L1", "L2", "L3"))
    method_rows(ax)
    ax.tick_params(length=0, pad=3)
    ax.spines[:].set_visible(False)
    for (i, j), value in np.ndenumerate(matrix):
        rgb = np.asarray(palette(norm(value))[:3])
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        dark = np.dot(linear, (0.2126, 0.7152, 0.0722)) < 0.179
        number = f"{value:+.2f}" if differences else f"{value:.2f}"
        if differences and number in ("-0.00", "+0.00"):
            number = "0.00"
        ax.text(j, i, number.replace("-", "−"), ha="center", va="center",
                fontsize=6.8, color="white" if dark else "#171717")
    cb = fig.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.035,
                      fraction=0.10, aspect=32)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    if differences:
        cb.locator = MaxNLocator(nbins=5, symmetric=True)
        cb.update_ticks()
    else:
        cb.set_ticks([0, 0.25, 0.5, 0.75, 1])
    cb.set_label(label, fontsize=7.2, labelpad=1.5)
    cb.ax.tick_params(labelsize=6.5, length=2)


def draw_benchmark(table):
    from matplotlib.lines import Line2D

    fig = new_figure(149)
    grid = fig.add_gridspec(3, 2, height_ratios=(0.17, 1, 1.12))
    key = fig.add_subplot(grid[0, :])
    key.axis("off")
    handles = [Line2D([], [], marker=mark, ls="none", color=color, markersize=5,
                      markeredgecolor="#262626", markeredgewidth=0.45, label=model)
               for model, color, mark in zip(MODELS, COLORS, MARKERS)]
    key.legend(handles=handles, loc="center", ncol=4, frameon=False, fontsize=7.1,
               handlelength=1, columnspacing=1.3)
    a, b, c, d = [fig.add_subplot(grid[r, col]) for r in (1, 2) for col in (0, 1)]
    for axis, title in zip((a, b, c, d), ("A   Recovery and diversity", "B   Distinct sequences per target",
                                          "C   Nativeness by CDR", "D   Diversity and nativeness")):
        style_panel(axis, title)

    diversity = metric_rows(table, DIV)
    scatter_means(a, metric_rows(table, AAR), diversity)
    a.set_xlabel("Mean all-CDR amino-acid recovery")
    a.set_ylabel("Normalized pairwise CDR diversity")
    a.set_ylim(bottom=0)
    unique = metric_rows(table, UNIQUE)
    method_rows(b)
    b.grid(axis="x", lw=0.4, color="#dddddd")
    b.set_xlabel("Distinct six-CDR sequences per 100 draws")
    b.set_xlim(-2, 126)
    b.set_xticks([0, 25, 50, 75, 100])
    for i, (model, color, mark) in enumerate(zip(MODELS, COLORS, MARKERS)):
        row = unique.loc[model]
        b.hlines(i, row.plot_ci95_low, row.plot_ci95_high, color=color, lw=1.2)
        b.scatter(row.plot_mean, i, s=30, marker=mark, color=color, edgecolor="#262626", lw=0.45)
        b.text(0.995, i, f"{row.plot_mean:.2f}", transform=b.get_yaxis_transform(),
               ha="right", va="center", fontsize=6.7)

    heatmap(fig, c, table, REGIONAL, differences=True)
    scatter_means(d, diversity, metric_rows(table, WHOLE))
    d.set_xlabel("Normalized pairwise CDR diversity")
    d.set_ylabel("Δ p-AbNatiV2 heavy–light score")
    d.axhline(0, color="#666666", lw=0.75, ls="--", zorder=1)
    d.set_xlim(left=0)

    # Reserve a small bottom margin for the extended D x-axis label.
    fig.get_layout_engine().set(rect=(0, 0.035, 1, 0.965))
    # Freeze the automatic layout and extend D to the C colorbar baseline.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    cbar_ax = fig.axes[-1]
    if cbar_ax in (key, a, b, c, d):
        raise RuntimeError("Panel C colorbar not found")
    pc, pd, pcb = c.get_position(), d.get_position(), cbar_ax.get_position()
    if not pcb.y0 < pc.y0 < pc.y1:
        raise RuntimeError("Unexpected colorbar position")
    d.set_position([pd.x0, pcb.y0, pd.width, pc.y1 - pcb.y0])
    fig.canvas.draw()
    if not (np.isclose(d.get_position().y0, cbar_ax.get_position().y0, rtol=0, atol=1e-8)
            and np.isclose(d.get_position().y1, c.get_position().y1, rtol=0, atol=1e-8)):
        raise RuntimeError("Panel alignment failed")
    print("[PASS] A=Recovery/diversity; B=Distinct; C=CDR nativeness; D=Diversity/nativeness")
    print("[PASS] D bottom aligned with C colorbar; D top aligned with C heatmap")
    return fig


def draw_recovery(table, targets):
    from matplotlib.lines import Line2D

    fig = new_figure(142 if targets is not None else 86)
    grid = fig.add_gridspec(2 if targets is not None else 1, 2, width_ratios=(1, 1.15))
    a = fig.add_subplot(grid[0, 0])
    b = fig.add_subplot(grid[0, 1])
    style_panel(a, "A   All-CDR recovery")
    style_panel(b, "B   Recovery by CDR")
    method_rows(a)
    a.grid(axis="x", lw=0.4, color="#dddddd")
    a.set_xlabel("Amino-acid recovery")
    for metric, marker, offset in ((AAR, "o", -0.13), (BEST, "D", 0.13)):
        values = metric_rows(table, metric)
        for i, (model, color) in enumerate(zip(MODELS, COLORS)):
            row = values.loc[model]
            a.hlines(i + offset, row.ci95_low, row.ci95_high, color=color, lw=1)
            a.plot([row.ci95_low, row.ci95_high], [i + offset] * 2, ls="none", marker="|",
                   markersize=3.3, markeredgewidth=0.75, color=color)
            a.scatter(row["mean"], i + offset, s=24, marker=marker,
                      facecolor=color if metric == AAR else "white", edgecolor=color, lw=0.95,
                      zorder=3)
    handles = [Line2D([], [], marker=m, ls="none", markersize=4.5,
                      markeredgecolor="#333333", markerfacecolor=face, label=label)
               for m, face, label in (("o", "#333333", "Mean"), ("D", "white", "Best of 100"))]
    a.legend(handles=handles, frameon=False, fontsize=7, loc="upper left",
             bbox_to_anchor=(0, -0.2), ncol=2, borderaxespad=0)
    heatmap(fig, b, table, REGIONAL_AAR, differences=False)
    if targets is not None:
        c = fig.add_subplot(grid[1, :])
        style_panel(c, "C   Within-target diversity across 100 draws")
        # Positions 1..7 follow the shared method order. Draw real outliers.
        arrays = [targets.loc[targets.model.eq(m), "value"].to_numpy() for m in MODELS]
        boxes = c.boxplot(arrays, widths=0.55, whis=1.5, patch_artist=True,
                          medianprops={"color": "#151515", "linewidth": 1.25},
                          flierprops={"marker": ".", "markersize": 2.1,
                                      "markeredgecolor": "#6B6B6B", "alpha": 0.5})
        for box, color in zip(boxes["boxes"], COLORS):
            box.set_facecolor(color)
            box.set_alpha(0.65)
        c.set_xticks(range(1, len(MODELS) + 1), MODELS, rotation=17, ha="right")
        c.set_ylabel("Normalized pairwise CDR diversity")
        c.set_ylim(bottom=0)
        c.grid(axis="y", lw=0.4, color="#dddddd")
    return fig


def fitz_module():
    try:
        import pymupdf as fitz
    except ModuleNotFoundError as exc:
        if exc.name != "pymupdf":
            raise
        try:
            import fitz
        except ImportError:
            fitz = None
        if not all(hasattr(fitz, name) for name in ("open", "Rect", "csRGB")):
            raise SystemExit("Assembling existing PDF/SVG panels requires PyMuPDF. "
                             "The benchmark command runs with Matplotlib and Pillow.") from None
    return fitz


def load_panel(path):
    fitz = fitz_module()
    if path.suffix.lower() not in (".pdf", ".svg"):
        raise ValueError(f"{path}: supply a vector PDF/SVG for assembly.")
    doc = fitz.open(path)
    try:
        if len(doc) != 1:
            raise ValueError(f"{path}: expected a single-page figure.")
        if not doc.is_pdf:
            data = doc.convert_to_pdf()
            doc.close()
            doc = fitz.open("pdf", data)
        if doc[0].rect.is_empty:
            raise ValueError(f"{path}: empty figure bounds.")
        return doc
    except Exception:
        doc.close()
        raise


def assemble(args, panels):
    fitz = fitz_module()
    clips = [doc[0].rect for doc in panels]
    used = set()
    for panel_id, left, top, right, bottom in args.crop:
        idx = int(panel_id) - 1
        if panel_id != idx + 1 or not 0 <= idx < len(panels) or idx in used:
            raise ValueError(f"--crop requires a unique 1-based panel index; got {panel_id}.")
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("--crop coordinates must enclose a rectangle inside [0, 1].")
        page = panels[idx][0].rect
        clips[idx] = fitz.Rect(page.x0 + page.width * left, page.y0 + page.height * top,
                               page.x0 + page.width * right, page.y0 + page.height * bottom)
        used.add(idx)
    cols = min(args.columns, len(panels))
    page_w = args.width_mm * POINTS_PER_MM
    margin, gap = 3 * POINTS_PER_MM, 3 * POINTS_PER_MM
    label_h = 15 if args.letters else 0
    cell_w = (page_w - 2 * margin - (cols - 1) * gap) / cols
    if cell_w <= 0:
        raise ValueError("Insufficient width for the chosen column count.")
    rows = math.ceil(len(panels) / cols)
    row_heights = [max(cell_w * clips[i].height / clips[i].width for i in
                       range(r * cols, min((r + 1) * cols, len(panels)))) for r in range(rows)]
    fixed = 2 * margin + (rows - 1) * gap + rows * label_h
    if args.height_mm is not None:
        available = args.height_mm * POINTS_PER_MM - fixed
        if available <= 0:
            raise ValueError("Increase the page height to fit the panels.")
        factor = available / sum(row_heights)
        row_heights = [h * factor for h in row_heights]
    with fitz.open() as out:
        page = out.new_page(width=page_w, height=fixed + sum(row_heights))
        y = margin
        for r, row_h in enumerate(row_heights):
            for c in range(cols):
                i = r * cols + c
                if i >= len(panels):
                    break
                x = margin + c * (cell_w + gap)
                if args.letters:
                    label = chr(65 + i) if i < 26 else str(i + 1)
                    page.insert_text((x, y + 10), label, fontsize=10, fontname="hebo")
                rect = fitz.Rect(x, y + label_h, x + cell_w, y + label_h + row_h)
                page.show_pdf_page(rect, panels[i], 0, clip=clips[i], keep_proportion=True)
            y += label_h + row_h + gap
        return out.tobytes(garbage=4, deflate=True)


@contextmanager
def output_paths(prefix):
    prefix = prefix.expanduser()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=prefix.parent) as temporary:
        temp = Path(temporary)

        def dest(ext):
            return temp / (prefix.name + ext)

        yield dest
        for artifact in sorted(temp.iterdir()):
            target = prefix.parent / artifact.name
            artifact.replace(target)
            print(target)


def write_rasters(image, formats, dest):
    if "tif" in formats:
        image.save(dest(".tif"), dpi=(DPI, DPI), compression="tiff_lzw")
    if "png" in formats:
        image.save(dest(".png"), dpi=(DPI, DPI))


def write_source_data(table, dest, *, notes=None, targets=None):
    records = table.assign(record_type="model_summary")
    if targets is not None:
        observations = targets.assign(record_type="target_observation", metric=DIV,
                                      panel="c", plot_unit="fraction")
        records = pd.concat((records, observations), ignore_index=True)
    records.to_csv(dest("_source_data.csv"), index=False)
    dest("_figure_notes.txt").write_text(notes if notes is not None else bench_notes(table),
                                         encoding="utf-8")


def save_benchmark(prefix, figure, formats, table, *, notes=None, targets=None):
    from PIL import Image

    with output_paths(prefix) as dest:
        for ext in ("pdf", "svg"):
            if ext in formats:
                figure.savefig(dest("." + ext), format=ext, facecolor="white")
        if {"tif", "png"} & formats:
            old_dpi = figure.dpi
            try:
                figure.set_dpi(DPI)
                canvas = figure.canvas  # draw_benchmark selects the Agg backend.
                canvas.draw()
                with Image.frombuffer("RGBA", canvas.get_width_height(), canvas.buffer_rgba(),
                                      "raw", "RGBA", 0, 1) as rgba:
                    with rgba.convert("RGB") as image:
                        write_rasters(image, formats, dest)
            finally:
                figure.set_dpi(old_dpi)
        write_source_data(table, dest, notes=notes, targets=targets)


def save_outputs(prefix, pdf_bytes, formats, *, svg_bytes=None, table=None):
    from PIL import Image

    fitz = fitz_module()
    with output_paths(prefix) as dest, fitz.open("pdf", pdf_bytes) as doc:
        if "pdf" in formats:
            dest(".pdf").write_bytes(pdf_bytes)
        if "svg" in formats:
            if svg_bytes is None:
                svg_bytes = doc[0].get_svg_image(text_as_path=True).encode("utf-8")
            dest(".svg").write_bytes(svg_bytes)
        if {"tif", "png"} & formats:
            pix = doc[0].get_pixmap(dpi=DPI, colorspace=fitz.csRGB, alpha=False)
            with Image.frombytes("RGB", (pix.width, pix.height), pix.samples) as image:
                del pix
                write_rasters(image, formats, dest)
        if table is not None:
            write_source_data(table, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    bench = sub.add_parser("benchmark", help="Draw the main four-panel seven-method comparison.")
    recovery = sub.add_parser("recovery", help="Draw the seven-method recovery and diversity supplement.")
    for p in (bench, recovery):
        p.add_argument("--benchmark-root", type=Path, default=ROOT)
        group = p.add_mutually_exclusive_group()
        group.add_argument("--benchmark-a-summary", type=Path)
        group.add_argument("--combined-summary", type=Path,
                           help="Read the BenchmarkA rows from a combined long summary.")
    bench.add_argument("--a2-summary", type=Path, help=argparse.SUPPRESS)  # Older commands may pass it.
    bench.add_argument("--naturalness-summary", type=Path)
    bench.set_defaults(default_prefix="fig2")
    recovery.add_argument("--target-metrics", type=Path,
                          help="One row per target and method. Default: target_metrics.csv alongside the "
                               "sequence summary, if present. Otherwise draw panels a and b.")
    recovery.set_defaults(default_prefix="fig_recovery")
    panel = sub.add_parser("assemble", help="Lay out existing one-page vector panels in row-major order.")
    panel.add_argument("panels", nargs="+", type=Path)
    panel.add_argument("--columns", type=int, default=2)
    panel.add_argument("--width-mm", type=float, default=178)
    panel.add_argument("--height-mm", type=float, help="Default: size rows to the source aspect ratios.")
    panel.add_argument("--crop", nargs=5, type=float, action="append", default=[],
                       metavar=("PANEL", "LEFT", "TOP", "RIGHT", "BOTTOM"),
                       help="Select a complete subpanel from a composite page. Index starts at 1. "
                            "Coordinates are fractions from the top left. May be repeated.")
    panel.add_argument("--letters", action="store_true", help="Add A, B, ... to unlettered panels only.")
    panel.set_defaults(default_prefix="assembled")
    for p in (bench, recovery, panel):
        p.add_argument("--check-only", action="store_true", help="Inspect inputs without writing files.")
        p.add_argument("--out", type=Path, help="Output prefix without extension.")
        p.add_argument("--formats", default="pdf,svg,tif,png", help="Comma-separated subset of pdf,svg,tif,png.")
    args = parser.parse_args()
    prefix = args.out or Path(args.default_prefix)
    formats = {x.strip().lower() for x in args.formats.split(",")}
    if "tiff" in formats:
        formats.discard("tiff")
        formats.add("tif")
    if not formats or not formats <= {"pdf", "svg", "tif", "png"}:
        parser.error("Unknown output format.")
    if args.command in ("benchmark", "recovery"):
        targets = None
        if args.command == "benchmark":
            table = load_benchmark(args)
            notes = bench_notes(table)
        else:
            table, targets = load_recovery(args)
            notes = recovery_notes(table, targets)
            if targets is None:
                print(f"[INFO] Drawing recovery panels a and b. Provide --target-metrics to include "
                      f"the distribution in panel c. Checked {sequence_summary_path(args).with_name('target_metrics.csv')}.")
        print(notes, end="")
        if args.check_only:
            return
        figure = draw_benchmark(table) if args.command == "benchmark" else draw_recovery(table, targets)
        import matplotlib.pyplot as plt
        try:
            save_benchmark(prefix, figure, formats, table, notes=notes, targets=targets)
        finally:
            plt.close(figure)
    else:
        if args.columns < 1 or not math.isfinite(args.width_mm) or args.width_mm <= 0 or (
                args.height_mm is not None and (not math.isfinite(args.height_mm) or args.height_mm <= 0)):
            parser.error("Supply positive page dimensions and a positive column count.")
        targets = {Path(str(prefix) + "." + f).expanduser().resolve() for f in formats}
        if any(p.expanduser().resolve() in targets for p in args.panels):
            parser.error("Choose an output prefix different from the input panels.")
        panels = []
        try:
            for path in args.panels:
                doc = load_panel(path.expanduser())
                panels.append(doc)
                n_images = len(doc[0].get_image_info())
                print(f"{path}: {doc[0].rect.width:.1f} × {doc[0].rect.height:.1f} pt, "
                      f"{n_images} embedded raster object(s)")
            pdf = assemble(args, panels)
            if not args.check_only:
                save_outputs(prefix, pdf, formats)
        finally:
            for doc in panels:
                doc.close()


if __name__ == "__main__":
    main()
