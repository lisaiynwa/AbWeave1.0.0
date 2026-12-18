#!/usr/bin/env python3
"""Draw AbWeave manuscript Figures 5 and 6 from the E2/E3, v533 and v49.1 CSVs.

Run in the existing xabgen environment. Use --fig 5 without any OpenMM input.
Figure-specific source data use fractions (never percentages) for rates and scores.
"""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


VARIANTS = {
    "full": ("Full", "#0072B2", "o"),
    "no_oas": ("No OAS", "#B65C94", "P"),
    "node_only": ("Node only", "#008667", "D"),
    "node_pair": ("Node + pair", "#B37400", "^"),
    "recycle1": ("Recycle = 1", "#545760", "s"),
    "no_interface": ("No interface", "#CA5200", "v"),
    "no_pairdist": ("No pair distance", "#399BC2", "X"),
}
MODES = {
    "generated": ("Generated sequence", "#16698A", "o"),
    "fixed_sequence": ("Fixed sequence", "#A24C23", "s"),
}
CONDITIONS = ("true", "decoy", "none")
PAIRED = ("true_minus_decoy", "true_minus_none")
N_E2, N_STRICT, N_CLUSTERS = 100, 893, 493
BOOT, SEED = 5000, 2026  # Only for the new decoy-site intervals in 5C.
JOINT = "pass_lit_joint3"
MECH = "_manuscript_mechanisms_v1"
BC_REL = Path("_native_fullatom_reference_v49/report893_nativefull_v491/"
              "Table_BC_absolute_and_openmm_effect.csv")
BASE5 = "Fig5_epitope_conditioning_and_diversity"
BASE6 = "Fig6_screening_and_minimization"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path, columns):
    if not path.is_file():
        raise FileNotFoundError(f"Missing input: {path}")
    header = pd.read_csv(path, nrows=0)
    missing = set(columns) - set(header)
    check(not missing, f"{path.name}: missing columns {sorted(missing)}")
    return pd.read_csv(path, usecols=list(columns), low_memory=False)


def finite(df, columns, label):
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="raise")
        check(np.isfinite(df[col].to_numpy(dtype=float)).all(), f"{label}: invalid {col}")


def in_range(values, lo, hi):
    a = np.asarray(values, dtype=float)
    return ((a >= lo - 1e-10) & (a <= hi + 1e-10)).all()


def variant_rows(df, label):
    check(len(df) == len(VARIANTS) and set(df.variant) == set(VARIANTS),
          f"{label}: expected one result for each of the seven variants")
    return df.set_index("variant").loc[list(VARIANTS)]


def reported_intervals(df, n, clusters, label):
    finite(df, ["mean", "ci95_low", "ci95_high", "n_targets", "n_pdb_clusters"], label)
    check((df.ci95_low <= df.ci95_high).all(), f"{label}: reversed confidence interval")
    check(df.n_targets.eq(n).all() and df.n_pdb_clusters.eq(clusters).all(),
          f"{label}: unexpected target or PDB-cluster count")


def read_fig5(eval_root):
    e2 = eval_root / MECH / "E2_epitope"
    e3 = eval_root / MECH / "E3_quality_diversity"
    stat_file = e2 / "Table_E2_PDBcluster_statistics.csv"
    raw_file = e2 / "Table_E2_candidate_epitope_intervention.csv"
    e3_file = e3 / "Table_E3_variant_PDBcluster_CI.csv"
    stat_cols = ["mean", "ci95_low", "ci95_high", "n_targets", "n_pdb_clusters"]

    stats = read_csv(stat_file, ["mode", "contrast", "type", "metric"] + stat_cols)
    stats = stats[stats.metric.eq("native_epi_recall_ca")].copy()
    expected = {(mode, tag, key) for mode in MODES
                for tag, keys in [("absolute", CONDITIONS), ("paired", PAIRED)] for key in keys}
    keys = ["mode", "type", "contrast"]
    check(not stats.duplicated(keys).any() and set(map(tuple, stats[keys].to_numpy())) == expected,
          f"{stat_file.name}: missing or duplicate E2 results")
    reported_intervals(stats, N_E2, N_E2, "E2 native recall")
    stats = stats.set_index(keys)

    native, intended = "native_epi_recall_ca", "intended_epi_recall_ca"
    raw = read_csv(raw_file, ["sample_id", "pdb_id", "mode", "condition", "candidate_index",
                              native, intended])
    row_keys = ["sample_id", "mode", "condition", "candidate_index"]
    check(not raw[row_keys + ["pdb_id"]].isna().any().any() and not raw.duplicated(row_keys).any(),
          f"{raw_file.name}: empty or duplicate candidate key")
    ids = raw[["sample_id", "pdb_id"]].drop_duplicates()
    check(len(ids) == ids.sample_id.nunique() == ids.pdb_id.nunique() == N_E2,
          f"{raw_file.name}: expected 100 targets from distinct PDBs")
    sizes = raw.groupby(["sample_id", "mode", "condition"]).size()
    check(set(raw["mode"]) == set(MODES) and set(raw.condition) == set(CONDITIONS)
          and len(sizes) == N_E2 * 6 and sizes.eq(5).all(),
          f"{raw_file.name}: expected five candidates per target, condition and mode")
    finite(raw, [native], "E2 candidate native recall")
    check(in_range(raw[native], 0, 1), "E2: native recall outside [0, 1]")
    decoy = raw.loc[raw.condition.eq("decoy")].copy()
    finite(decoy, [intended], "E2 candidate decoy-site recall")
    check(in_range(decoy[intended], 0, 1), "E2: decoy-site recall outside [0, 1]")
    by_target = raw.groupby(["sample_id", "mode", "condition"])[native].mean()
    patch = decoy.groupby(["pdb_id", "mode"])[intended].mean().unstack("mode")
    patch = patch.loc[:, list(MODES)].sort_index()
    # One target per PDB. Use the same cluster draws for both sequence modes.
    rng = np.random.default_rng(SEED)
    values = patch.to_numpy(dtype=float)
    draws = rng.integers(0, len(values), size=(BOOT, len(values)))
    decoy_ci = np.quantile(values[draws].mean(axis=1), [0.025, 0.975], axis=0)

    cutoff = 8.0  # Value in the supplied E2 run (original default).
    audit_path = e2 / "audit_E2.json"
    if audit_path.is_file():
        settings = json.loads(audit_path.read_text(encoding="utf-8")).get("settings", {})
        cutoff = float(settings.get("contact_cutoff", cutoff))
        check(np.isfinite(cutoff) and cutoff > 0, "E2: invalid contact cutoff")

    rows = []
    for j, mode in enumerate(MODES):
        table = by_target.xs(mode, level="mode").unstack("condition")
        for panel, typ, contrasts in [("A", "absolute", CONDITIONS), ("B", "paired", PAIRED)]:
            for contrast in contrasts:
                entry = stats.loc[(mode, typ, contrast)]
                if typ == "absolute":
                    observed = table[contrast].mean()
                else:
                    other = contrast.split("_minus_")[1]
                    observed = (table["true"] - table[other]).mean()
                check(np.isclose(observed, entry["mean"], atol=1.1e-6, rtol=0),
                      f"E2 candidate means disagree with {stat_file.name}: {mode}/{contrast}")
                rows.append(dict(panel=panel, mode=mode, label=contrast,
                                 metric=native, estimate=entry["mean"], ci_low=entry.ci95_low,
                                 ci_high=entry.ci95_high, n_targets=N_E2, n_pdb_clusters=N_E2,
                                 source=stat_file.name))
        rows.append(dict(panel="C", mode=mode, label="decoy", metric=intended,
                         estimate=values[:, j].mean(), ci_low=decoy_ci[0, j],
                         ci_high=decoy_ci[1, j], n_targets=N_E2, n_pdb_clusters=N_E2,
                         source=raw_file.name))

    d = read_csv(e3_file, ["metric", "variant"] + stat_cols)
    needed = ["diversity_hamming", "contact_f1_mean"]
    d = d[d.metric.isin(needed)].copy()
    reported_intervals(d, N_STRICT, N_CLUSTERS, "E3 operating points")
    check(in_range(d[["mean", "ci95_low", "ci95_high"]], 0, 1), "E3: score outside [0, 1]")
    x, y = [variant_rows(d[d.metric.eq(m)], m) for m in needed]
    for v in VARIANTS:
        rows.append(dict(panel="D", variant=v, metric="contact_f1_mean",
                         estimate=y.at[v, "mean"], ci_low=y.at[v, "ci95_low"],
                         ci_high=y.at[v, "ci95_high"], x_metric="diversity_hamming",
                         x=x.at[v, "mean"], x_ci_low=x.at[v, "ci95_low"], x_ci_high=x.at[v, "ci95_high"],
                         n_targets=N_STRICT, n_pdb_clusters=N_CLUSTERS, source=e3_file.name))
    return pd.DataFrame(rows), cutoff


def read_fig6(eval_root, bc_file):
    screen = eval_root / "_literature_properties_893_v533"
    rate_file = screen / "Table_variant_rate_bounds_PDB_bootstrap.csv"
    coverage_file = screen / "Table_893x7_target_property_pass_bounds.csv"
    lo_ci, hi_ci = "pdb_bootstrap_ci95_lower_rate_low", "pdb_bootstrap_ci95_lower_rate_high"
    rate_cols = ["rate_lower", "rate_upper", lo_ci, hi_ci, "n_targets", "n_clusters"]
    rates = read_csv(rate_file, ["variant", "metric"] + rate_cols)
    rates = variant_rows(rates[rates.metric.eq(JOINT)], rate_file.name)
    finite(rates, rate_cols, rate_file.name)
    check(rates.n_targets.eq(N_STRICT).all() and rates.n_clusters.eq(N_CLUSTERS).all(),
          f"{rate_file.name}: unexpected cohort size")
    check(in_range(rates[rate_cols[:4]], 0, 1) and (rates.rate_lower <= rates.rate_upper).all()
          and (rates[lo_ci] <= rates[hi_ci]).all(), f"{rate_file.name}: invalid rates or intervals")

    cand_lo, cand_hi = JOINT + "_lower", JOINT + "_upper"
    cov_lo, cov_hi = JOINT + "_PassAt10_lower", JOINT + "_PassAt10_upper"
    cov = read_csv(coverage_file, ["sample_id", "variant", cand_lo, cand_hi, cov_lo, cov_hi])
    finite(cov, [cand_lo, cand_hi, cov_lo, cov_hi], coverage_file.name)
    check(not cov[["sample_id", "variant"]].isna().any().any() and set(cov.variant) == set(VARIANTS)
          and len(cov) == N_STRICT * 7 and cov.sample_id.nunique() == N_STRICT
          and not cov.duplicated(["sample_id", "variant"]).any(),
          f"{coverage_file.name}: expected 893 common targets for all seven variants")
    check(cov[[cov_lo, cov_hi]].isin([0, 1]).all().all() and (cov[cov_lo] <= cov[cov_hi]).all()
          and in_range(cov[[cand_lo, cand_hi]], 0, 1) and (cov[cand_lo] <= cov[cand_hi]).all(),
          f"{coverage_file.name}: inconsistent lower and upper bounds")
    means = cov.groupby("variant")[[cand_lo, cand_hi, cov_lo, cov_hi]].mean().reindex(rates.index)
    check(np.allclose(rates[["rate_lower", "rate_upper"]], means[[cand_lo, cand_hi]],
                      atol=1.1e-6, rtol=0), "Candidate-rate summaries disagree with target rows")

    bc_cols = ["n_targets", "B_mean", "C_mean", "delta_C_minus_B", "delta_ci95_low", "delta_ci95_high"]
    bc = read_csv(bc_file, ["metric", "source", "variant"] + bc_cols)
    metrics = ["clash_atom_pairs_lt2a", "fnat"]
    bc["metric"] = bc["metric"].astype("string").str.strip().str.lower()
    bc = bc[bc.source.astype(str).str.strip().eq("BC") & bc.metric.isin(metrics)].copy()
    finite(bc, bc_cols, bc_file.name)
    check(bc.n_targets.eq(N_STRICT).all() and (bc.delta_ci95_low <= bc.delta_ci95_high).all()
          and np.allclose(bc.C_mean - bc.B_mean, bc.delta_C_minus_B, atol=1.1e-5, rtol=0),
          f"{bc_file.name}: inconsistent cohort, paired effect or interval")
    clashes, fnat = [variant_rows(bc[bc.metric.eq(m)], "BC " + m) for m in metrics]
    check((clashes[["B_mean", "C_mean"]] >= 0).all().all()
          and in_range(fnat[["B_mean", "C_mean"]], 0, 1), "BC means outside metric range")

    rows = []
    for v in VARIANTS:
        shared = dict(variant=v, n_targets=N_STRICT)
        rows.append(dict(panel="A", metric=JOINT, lower=rates.at[v, "rate_lower"],
                         upper=rates.at[v, "rate_upper"], lower_rate_ci_low=rates.at[v, lo_ci],
                         lower_rate_ci_high=rates.at[v, hi_ci], source=rate_file.name, **shared))
        rows.append(dict(panel="B", metric="target_PassAt10", lower=means.at[v, cov_lo],
                         upper=means.at[v, cov_hi], source=coverage_file.name, **shared))
        for panel, metric, table in [("C", metrics[0], clashes), ("D", metrics[1], fnat)]:
            data = table.loc[v, bc_cols[1:]].to_dict()
            rows.append(dict(panel=panel, metric=metric, source=str(bc_file), **data, **shared))
    return pd.DataFrame(rows)


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
        "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "legend.fontsize": 7.3,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65, "xtick.major.size": 3,
        "axes.axisbelow": True, "axes.edgecolor": "#41464A", "text.color": "#1F2528",
        "axes.labelcolor": "#1F2528", "pdf.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def panel(ax, label, title, xlabel):
    ax.set_title(f"{label}   {title}", loc="left", weight="bold", pad=8)
    ax.set_xlabel(xlabel, labelpad=4)
    ax.grid(axis="x", color="#E4E7E9", linewidth=0.55)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.tick_params(axis="y", length=0)


def categories(ax, labels):
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)


def point(ax, x, y, color, marker, hollow=False, size=5.1):
    ax.plot(x, y, linestyle="none", marker=marker, markersize=size,
            markerfacecolor="white" if hollow else color, markeredgecolor=color,
            markeredgewidth=0.9, zorder=4)


def interval(ax, lo, hi, y, color):
    ax.hlines(y, lo, hi, color=color, linewidth=1.1, zorder=2)
    ax.vlines([lo, hi], y - 0.055, y + 0.055, color=color, linewidth=0.85, zorder=2)


def legend_key(label, color, marker, hollow=False):
    return Line2D([], [], linestyle="none", label=label, marker=marker,
                  markersize=5.3, markeredgewidth=1, markeredgecolor=color,
                  markerfacecolor="white" if hollow else color)


def draw_points(ax, rows, small=False):
    for r in rows.itertuples():
        _, color, marker = VARIANTS[r.variant]
        ax.hlines(r.estimate, r.x_ci_low, r.x_ci_high, color=color, lw=0.8, zorder=2)
        ax.vlines(r.x, r.ci_low, r.ci_high, color=color, lw=0.8, zorder=2)
        point(ax, r.x, r.estimate, color, marker, hollow=(r.variant == "full"),
              size=4.0 if small else 4.9)


def make_fig5(source, cutoff):
    fig, axes = plt.subplots(2, 2, figsize=(180 / 25.4, 155 / 25.4))
    fig.subplots_adjust(left=.145, right=.974, top=.884, bottom=.196, wspace=.59, hspace=.69)
    a, b, c, d = axes.flat
    mode_handles = [legend_key(lab, col, mark, m == "fixed_sequence")
                    for m, (lab, col, mark) in MODES.items()]
    fig.legend(handles=mode_handles, loc="upper center", bbox_to_anchor=(.5, .987),
               ncol=2, frameon=False, handletextpad=.35, columnspacing=2.4)
    for ax, tag, title, xlabel, keys, labels in [
        (a, "A", "Native epitope recall", "Fraction of native epitope contacted",
         CONDITIONS, ["True cue", "Decoy cue", "No cue"]),
        (b, "B", "Paired changes in recall", "Difference in native epitope recall",
         PAIRED, ["True − decoy", "True − none"]),
    ]:
        panel(ax, tag, title, xlabel)
        categories(ax, labels)
        s = source[source.panel.eq(tag)]
        for r in s.itertuples():
            _, col, marker = MODES[r.mode]
            y = keys.index(r.label) + (-.14 if r.mode == "generated" else .14)
            interval(ax, r.ci_low, r.ci_high, y, col)
            point(ax, r.estimate, y, col, marker, hollow=(r.mode == "fixed_sequence"))
        left = min(0., s.ci_low.min() * 1.08)
        right = max(.02, s.ci_high.max() * 1.1)
        ax.set_xlim(left - (.022 * (right-left) if tag == "B" else 0), right)
        if tag == "B":
            ax.axvline(0, ls="--", lw=.8, color="#65696C")

    panel(c, "C", "Contacts on the decoy patch", "Decoy epitope residues contacted (%)")
    categories(c, ["Generated", "Fixed sequence"])
    patch_rows = source[source.panel.eq("C")]
    top = max(.02, 100 * patch_rows[["ci_high", "estimate"]].to_numpy().max())
    c.set_xlim(0, top * 1.34)
    for r in patch_rows.itertuples():
        _, col, marker = MODES[r.mode]
        y = list(MODES).index(r.mode)
        interval(c, r.ci_low * 100, r.ci_high * 100, y, col)
        point(c, r.estimate * 100, y, col, marker, hollow=(r.mode == "fixed_sequence"))
        c.annotate(f"{100*r.estimate:.2f}%", (100 * max(r.ci_high, r.estimate), y),
                   xytext=(3, 0), textcoords="offset points", fontsize=7.1, va="center")

    panel(d, "D", "CDR diversity and Contact F1", "Mean pairwise CDR Hamming distance")
    d.set_ylabel("Contact F1 at Level B", labelpad=2)
    rows = source[source.panel.eq("D")]
    draw_points(d, rows)
    d.margins(x=.09, y=.13)
    d.tick_params(axis="y", length=3)
    d.yaxis.set_major_locator(MaxNLocator(nbins=4))
    # Magnify the five closely spaced configurations. Keep the original coordinates.
    dense = rows[~rows.variant.isin(["node_only", "recycle1"])]
    x0, x1 = dense.x_ci_low.min(), dense.x_ci_high.max()
    y0, y1 = dense.ci_low.min(), dense.ci_high.max()
    padx = max(.0015, .08 * (x1 - x0))
    pady = max(.0015, .08 * (y1 - y0))
    bounds = (x0 - padx, x1 + padx, y0 - pady, y1 + pady)
    rect = Rectangle((bounds[0], bounds[2]), bounds[1] - bounds[0], bounds[3] - bounds[2],
                     fill=False, edgecolor="#7D8488", ls=":", lw=.7, zorder=1)
    d.add_patch(rect)
    zoom = d.inset_axes([.13, .14, .47, .46])
    zoom.set_facecolor("white")
    for sp in zoom.spines.values():
        sp.set_visible(True)
        sp.set_color("#7D8488")
        sp.set_linewidth(.55)
    draw_points(zoom, dense, small=True)
    zoom.set_xlim(*bounds[:2])
    zoom.set_ylim(*bounds[2:])
    zoom.xaxis.set_major_locator(MaxNLocator(nbins=3, prune="both", min_n_ticks=2))
    zoom.yaxis.set_major_locator(MaxNLocator(nbins=3, prune="both", min_n_ticks=2))
    zoom.tick_params(length=2, pad=1.2, labelsize=6.0)
    handles = [legend_key(lab, col, mark, v == "full") for v, (lab, col, mark) in VARIANTS.items()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .024), ncol=4,
               frameon=False, handletextpad=.3, columnspacing=1.35)
    caption = (
        "Figure 5. Epitope conditioning and sequence diversity. "
        "A, Fraction of residues in the native epitope contacted under each cue. "
        "In generated-sequence mode each cue supplied its own candidate sequences. In fixed-sequence "
        "mode the five sequences sampled with the true cue for each target were reused under all cues. "
        "B, Within-target differences in native epitope recall. C, Percentage of residues in the "
        "designated decoy patch contacted when the decoy cue was supplied. "
        f"A–C use a {cutoff:g} Å Cα distance cutoff and weight the 100 targets equally "
        "(one PDB per target). A and B use the original 95% PDB-cluster bootstrap intervals. "
        f"In C, five candidates were averaged within each target and mode. The 95% percentile "
        f"intervals use {BOOT:,} paired PDB resamples (seed {SEED}). "
        "D, Mean normalized Hamming distance across the 45 CDR sequence pairs among ten designs per "
        "target, plotted against mean pre-minimization (Level B) Contact F1. Each point represents one "
        "configuration across 893 targets. Horizontal and vertical lines show the marginal 95% "
        "PDB-cluster bootstrap intervals across 493 PDB clusters. The inset enlarges the five "
        "configurations in the dotted box. Node + pair has global context disabled."
    )
    native_rows = source[(source.panel == "A") & (source["mode"] == "generated")].set_index("label")
    decoy_vals = patch_rows.set_index("mode").estimate
    alt = (f"Across generated candidates, native epitope recall averages "
           f"{native_rows.at['true','estimate']:.3f} under the true cue, "
           f"{native_rows.at['decoy','estimate']:.3f} under the decoy cue and "
           f"{native_rows.at['none','estimate']:.3f} without a cue. Under the decoy cue, "
           f"{100*decoy_vals['generated']:.2f}% of the decoy patch is contacted in generated mode "
           f"and {100*decoy_vals['fixed_sequence']:.2f}% in fixed mode. The scatterplot compares "
           "seven configurations on CDR sequence diversity and reference contact recovery.")
    return fig, caption, alt


def bound_label(lo, hi):
    if np.isclose(lo, hi, rtol=0, atol=1e-12):
        return f"{100*lo:.2f}"
    return f"{100*lo:.2f}–{100*hi:.2f}"


def make_fig6(source):
    fig, axes = plt.subplots(2, 2, figsize=(178 / 25.4, 144 / 25.4))
    fig.subplots_adjust(left=.17, right=.975, top=.93, bottom=.17, wspace=.24, hspace=.66)
    a, b, c, d = axes.flat
    labels = [info[0] for info in VARIANTS.values()]
    for ax, tag, title, xlabel, show_labels in [
        (a, "A", "Passing candidates", "Joint3 pass rate (%)", True),
        (b, "B", "Targets with a passing design", "Coverage with ten designs (%)", False),
        (c, "C", "Atomic clashes", "Mean atom pairs <2 Å", True),
        (d, "D", "Native contact recovery", r"Change in $F_\mathrm{nat}$ (post − pre)", False),
    ]:
        panel(ax, tag, title, xlabel)
        categories(ax, labels if show_labels else [""] * len(labels))
        ax.grid(axis="y", color="#EFF0F1", linewidth=.45)
    for ax, tag in [(a, "A"), (b, "B")]:
        table = source[source.panel.eq(tag)].set_index("variant")
        # Reserve a distinct right-hand band for values and identification bounds.
        cap = max(table.upper.max(), table.lower_rate_ci_high.max()) if tag == "A" else table.upper.max()
        ax.set_xlim(0, max(1., 100 * cap) * 1.08)
        for j, (v, (_, col, mark)) in enumerate(VARIANTS.items()):
            r = table.loc[v]
            if tag == "A":
                interval(ax, 100*r.lower_rate_ci_low, 100*r.lower_rate_ci_high, j, col)
            ax.hlines(j, 100*r.lower, 100*r.upper, lw=2.0, color=col)
            point(ax, 100*r.lower, j, col, mark, size=4.7)
            if r.upper > r.lower + 1e-12:
                ax.plot(100*r.upper, j, marker="|", color=col, ms=6, zorder=5)
    # All percentage labels share a right edge, independent of point position.
    # Shrink the two top data axes to provide this space within each original cell.
    for ax, tag in [(a, "A"), (b, "B")]:
        box = ax.get_position()
        ax.set_position([box.x0, box.y0, box.width*.74, box.height])
        data = source[source.panel.eq(tag)].set_index("variant")
        for j, v in enumerate(VARIANTS):
            r = data.loc[v]
            ax.text(1.355, j, bound_label(r.lower, r.upper), transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=7, clip_on=False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))

    d.axvline(0, color="#666C70", linestyle="--", lw=.85)
    stages = source[source.panel.eq("C")].set_index("variant")
    effects = source[source.panel.eq("D")].set_index("variant")
    for j, (v, (_, col, mark)) in enumerate(VARIANTS.items()):
        pair, delta = stages.loc[v], effects.loc[v]
        c.hlines(j, min(pair.B_mean, pair.C_mean), max(pair.B_mean, pair.C_mean),
                 color=col, lw=1.2)
        point(c, pair.B_mean, j, col, "o", hollow=True)
        point(c, pair.C_mean, j, col, "s", size=4.3)
        interval(d, delta.delta_ci95_low, delta.delta_ci95_high, j, col)
        point(d, delta.delta_C_minus_B, j, col, mark)
    max_clash = max(stages.B_mean.max(), stages.C_mean.max(), .01)
    c.set_xlim(-max_clash*.035, max_clash*1.07)
    c.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    low = min(0, effects.delta_ci95_low.min(), effects.delta_C_minus_B.min())
    high = max(0, effects.delta_ci95_high.max(), effects.delta_C_minus_B.max())
    pad = max(.0002, .08*(high-low))
    d.set_xlim(low-pad, high+pad)
    fig.legend(handles=[legend_key("Level B (pre-OpenMM)", "#4B5156", "o", True),
                        legend_key("Level C (post-OpenMM)", "#4B5156", "s")],
               loc="lower center", bbox_to_anchor=(.53, .024), ncol=2,
               frameon=False, handletextpad=.4, columnspacing=2)
    caption = (
        "Figure 6. Candidate screening and OpenMM minimization across seven configurations. "
        "Each configuration contributed ten designs for each of 893 common targets. "
        "A, Candidate-level pass rate for the joint literature-based FvCSP, FvNetCharge and HISum "
        "screen (Joint3). Markers denote the lower pass-rate bound. Whiskers show its original "
        "95% PDB-cluster bootstrap interval (493 PDB clusters). B, Fraction of targets with at "
        "least one passing design among ten. In A and B the printed range gives the lower and "
        "upper rates compatible with unscorable Joint3 outcomes. A single value denotes coincident "
        "bounds. Panel B displays missing-data bounds only. C, Mean number of atom pairs closer "
        "than 2 Å before and after minimization. D, Paired change in the fraction of native "
        "antibody–antigen contacts recovered (Fnat), calculated as Level C minus Level B. "
        "Whiskers in D are the 95% intervals supplied in the native full-atom reference summary. "
        "Node + pair has global context disabled."
    )
    candidate = source[source.panel.eq("A")].set_index("variant").loc["full"]
    covered = source[source.panel.eq("B")].set_index("variant").loc["full"]
    full = stages.loc["full"]
    alt = (f"For Full, {bound_label(candidate.lower, candidate.upper)}% of candidates pass "
           f"Joint3 and {bound_label(covered.lower, covered.upper)}% of targets have at least "
           f"one passing candidate. Mean atomic clashes change from {full.B_mean:.2f} to "
           f"{full.C_mean:.3f} after minimization. The paired mean change in Full Fnat is "
           f"{effects.at['full','delta_C_minus_B']:+.3f}. All panels include seven configurations.")
    return fig, caption, alt


def export(fig, source, caption, alt, folder, base, formats, dpi):
    try:
        for fmt in formats:
            options = {"pil_kwargs": {"compression": "tiff_lzw"}} if fmt == "tiff" else {}
            # Preserve page dimensions and text placement across all four formats.
            fig.savefig(folder / f"{base}.{fmt}", format=fmt, dpi=dpi, **options)
        source.to_csv(folder / f"{base}_source_data.csv", index=False, float_format="%.12g")
        (folder / f"{base}_legend.txt").write_text(caption + "\n\nAlt text: " + alt + "\n",
                                                  encoding="utf-8")
    finally:
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-root", type=Path, default=Path("/data/lis/xabgen_v2/outputs/abweave_nmi_ablation_v1"))
    p.add_argument("--fig", choices=["5", "6", "all"], default="all")
    p.add_argument("--bc-summary", type=Path, help="Native v49.1 B/C table, including a copy from the 5060")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--formats", default="pdf,svg,png,tiff", help="Comma-separated pdf,svg,png,tiff")
    p.add_argument("--dpi", type=int, default=1200, help="Raster resolution (default: 1200)")
    args = p.parse_args()
    formats = list(dict.fromkeys(x.strip().lower() for x in args.formats.split(",")))
    if not set(formats) <= {"pdf", "svg", "png", "tiff"} or args.dpi <= 0:
        p.error("Use --formats pdf,svg,png,tiff (or a subset) and positive --dpi")
    root = args.eval_root.expanduser()
    dst = (args.output_dir or root / "_manuscript_fig5_fig6").expanduser()
    bc = (args.bc_summary or root / BC_REL).expanduser()
    style()
    try:
        tasks = {}
        if args.fig in ("5", "all"):
            src, cutoff = read_fig5(root)
            tasks[BASE5] = (src, make_fig5, (cutoff,))
            print(f"[Fig5] E2: {N_E2} independent PDB targets. E3: {N_STRICT} targets, {N_CLUSTERS} PDB clusters.")
        if args.fig in ("6", "all"):
            src = read_fig6(root, bc)
            tasks[BASE6] = (src, make_fig6, ())
            print(f"[Fig6] Literature-based Joint3: {N_STRICT} targets × 7 variants × 10 candidates.")
            print(f"[Fig6] Pre/post OpenMM: {bc}")
        dst.mkdir(parents=True, exist_ok=True)
        # A malformed input or failed export leaves existing figures intact.
        with TemporaryDirectory(prefix=".fig56-", dir=dst) as tmp:
            work = Path(tmp)
            for base, (data, draw, extra) in tasks.items():
                fig, caption, alt = draw(data, *extra)
                export(fig, data, caption, alt, work, base, formats, args.dpi)
            for path in sorted(work.iterdir()):
                path.replace(dst / path.name)
                print(f"[WROTE] {dst / path.name}")
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(f"[ERROR] {exc}")





PUBLICATION_ORIGINAL_SHA256 = '3e745a19eac63d916942b50bc8abe4bd34967d0b59d5a5a9bcd2a41bd9aad615'

def publication_export(fig, out, name, dpi):
    from PIL import Image
    w,h=fig.get_size_inches()*25.4
    if abs(w-178)>1e-6: raise ValueError(f'Unexpected width: {w}')
    plt.rcParams['savefig.bbox']=None
    fig.canvas.draw()
    b=fig.get_tightbbox(fig.canvas.get_renderer()); fw,fh=fig.get_size_inches()
    if b is not None and min(b.x0,b.y0,fw-b.x1,fh-b.y1)<-.02:
        print('[WARN] Check preview for clipping')
    for ext in ('pdf','svg','eps'):
        fig.savefig(out/f'{name}.{ext}', facecolor='white',bbox_inches=None)
    fig.savefig(out/f'{name}_preview.png',dpi=250,facecolor='white',bbox_inches=None)
    old=fig.dpi
    try:
        fig.set_dpi(dpi); fig.canvas.draw()
        with Image.frombuffer('RGBA',fig.canvas.get_width_height(),fig.canvas.buffer_rgba(),'raw','RGBA',0,1) as im:
            with im.convert('RGB') as rgb:
                rgb.save(out/f'{name}.tif',dpi=(dpi,dpi),compression='tiff_lzw')
    finally: fig.set_dpi(old)
    with Image.open(out/f'{name}.tif') as im:
        if im.mode!='RGB' or any(abs(x-dpi)>1 for x in im.info['dpi']) or abs(im.width-w/25.4*dpi)>1.1 or abs(im.height-h/25.4*dpi)>1.1:
            raise ValueError('TIFF export verification failed')
        report={'width_mm':float(w),'height_mm':float(h),'width_px':im.width,'height_px':im.height,'dpi':dpi,'mode':im.mode}
    (out/f'{name}_format.json').write_text(json.dumps(report,indent=2)+'\n')
    plt.close(fig)
    print(f'[PASS] {name}: {w:.2f} x {h:.2f} mm, RGB {dpi} dpi')

def publication_main():
    import hashlib
    p=argparse.ArgumentParser(description='Figure 7 only: direct redraw using local bcfix readers and plot function')
    p.add_argument('--eval-root',type=Path,required=True)
    p.add_argument('--bc-summary',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--dpi',type=int,default=1200)
    a=p.parse_args()
    if a.dpi<1200: p.error('Use at least 1200 dpi for final line artwork')
    source=read_fig6(a.eval_root,a.bc_summary)
    def require(ok,msg):
        if not ok: raise ValueError(msg)
    require(len(source)==28 and source.n_targets.eq(893).all() and not source.duplicated(['panel','variant']).any() and set(source.panel)==set('ABCD'),'Expected 28 strict893 rows')
    require(all(set(g.variant)==set(VARIANTS) for _,g in source.groupby('panel')),'Variant mismatch')
    full=source[source.variant.eq('full')].set_index('panel')
    require(abs(full.at['A','lower']-.0665)<.00006 and abs(full.at['B','lower']-.3427)<.00006,'Wrong Joint3 rates')
    require(np.allclose([full.at['D','B_mean'],full.at['D','C_mean']],[.495218,.482190],atol=1.1e-6,rtol=0),'Wrong B/C version')
    print('[PASS] Figure 7: 28 rows, frozen Joint3 and strict893 B/C checks')
    if a.check_only: return
    require(not a.out.exists(),'Output exists; choose new directory')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    style(); plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    with TemporaryDirectory(prefix='.fig7_',dir=a.out.parent) as tmp:
        work=Path(tmp)/'result'; work.mkdir()
        fig,caption,alt=make_fig6(source)
        publication_export(fig,work,'Fig7',a.dpi)
        source.to_csv(work/'Fig7_source_data.csv',index=False,float_format='%.12g')
        (work/'Fig7_figure_notes.txt').write_text('Figure 7. '+caption.split('. ',1)[-1]+'\n\nAlt text: '+alt+'\n',encoding='utf-8')
        (work/'input_manifest.json').write_text(json.dumps({'bc_summary':str(a.bc_summary.resolve()),'bc_sha256':hashlib.sha256(a.bc_summary.read_bytes()).hexdigest(),'eval_root':str(a.eval_root.resolve()),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'original_script_sha256':PUBLICATION_ORIGINAL_SHA256},indent=2)+'\n')
        work.rename(a.out)
    print('[DONE]',a.out)

if __name__=='__main__': publication_main()
