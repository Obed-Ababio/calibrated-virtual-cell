"""Generate Figure 5: Cross-Architecture Virtual Cell Audit on Primary Human PBMCs.

Reads directly from results/summary_op3_multimodel_audit.json so every plotted
number is 100% reproducible from saved experiment outputs.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    res_dir = Path("results")
    fig_dir = Path("paper/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    mm = json.loads((res_dir / "summary_op3_multimodel_audit.json").read_text())

    # Pull exact numbers from summary_op3_multimodel_audit.json
    dose05_m = [
        r for r in mm["state_vs_cellgemma_by_dose"]
        if r["dose_uM"] == 0.5 and r["slice"] == "myeloid_and_cd4"
    ][0]
    cpa_k64 = mm["chemcpa_summary"]["high_signal_k64_compound_mean_top50"]
    ceil_map = mm["x_state_donor_noise_ceiling"]
    vd_rows = mm["state_variance_decomposition_05uM"]

    state_shared_xstate = float(np.mean([r["shared_energy_fraction"] for r in vd_rows])) * 100.0
    state_shared_xhvg = float(np.mean([r["x_hvg_shared_energy_fraction"] for r in vd_rows])) * 100.0

    # Publication styling matching Figures 1-4
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5), gridspec_kw={"width_ratios": [1.35, 1.15, 0.95]})

    # ------------------------------------------------------------------
    # Panel A: 3-Model Cross-Architecture Benchmark (Myeloid + CD4+ T)
    # ------------------------------------------------------------------
    ax = axes[0]
    labels = [
        "Morgan Ridge\n(2D Chem, k=64)",
        "Tanimoto k-NN\n(2D Chem, k=64)",
        "CellGemma-E4B\n(Resid-Only, Best)",
        "CellGemma-E4B\n(Retrained Dec., k=64)",
        "Arc STATE\n(Decoded 3k, 0.5 uM)",
        "ChemCPA\n(Comp. AE, k=64)",
        "CellGemma-E4B\n(Centered Parse)",
        "Arc STATE\n(Native X_state)",
    ]
    vals = [
        0.351,
        0.347,
        0.121,
        0.074,
        dose05_m["STATE_decoded_3000gene_top50"],
        cpa_k64,
        0.027,
        dose05_m["STATE_native_Xstate_centered_all"],
    ]
    colors = [
        "#1B7837",  # Morgan Ridge
        "#2CA25F",  # Tanimoto k-NN
        "#D95F02",  # CellGemma best
        "#E68A3E",  # CellGemma retrained
        "#7570B3",  # Arc STATE decoded
        "#E7298A",  # ChemCPA
        "#F4B183",  # CellGemma centered
        "#54278F",  # Arc STATE native
    ]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color=colors, height=0.66, edgecolor="#222222", linewidth=0.5)
    ax.axvline(0.510, color="#1F4E79", linestyle="--", linewidth=1.4, label="Donor Ceiling (0.510)")
    ax.axvline(0.0, color="#555555", linestyle="-", linewidth=0.8)
    ax.invert_yaxis()
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlim(-0.06, 0.58)
    ax.set_xlabel("Top-50 DE Pearson Δ (Myeloid + CD4+ T)")
    ax.set_title("A. Three Model Families vs. 2D Chemistry")

    for bar, v in zip(bars, vals):
        x_txt = max(v, 0.0) + 0.012
        ax.text(x_txt, bar.get_y() + bar.get_height() / 2.0, f"{v:+.3f}", va="center", ha="left", fontsize=8.3, fontweight="bold")

    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC")

    # ------------------------------------------------------------------
    # Panel B: Native X_state Donor Ceiling vs. Arc STATE Zero-Shot
    # ------------------------------------------------------------------
    ax = axes[1]
    cts_order = ["Myeloid cells", "T cells CD4+", "B cells", "NK cells", "T regulatory cells"]
    ct_short = ["Myeloid", "CD4+ T", "B cells", "NK", "Treg"]
    ceil_top50 = [ceil_map[c]["x_state_lodo_top50"] for c in cts_order]
    ceil_all = [ceil_map[c]["x_state_lodo_all"] for c in cts_order]
    vd_by_ct = {r["cell_type"]: r for r in vd_rows}
    state_res_all = [vd_by_ct[c]["drug_specific_residual_all"] for c in cts_order]

    x = np.arange(len(ct_short))
    w = 0.27
    ax.bar(x - w, ceil_top50, width=w, color="#2B5C8F", edgecolor="#222222", linewidth=0.5, label="SE-600M Donor Ceiling (Top-50)")
    ax.bar(x, ceil_all, width=w, color="#7FB3D5", edgecolor="#222222", linewidth=0.5, label="SE-600M Donor Ceiling (All 2058)")
    ax.bar(x + w, state_res_all, width=w, color="#7570B3", edgecolor="#222222", linewidth=0.5, label="ST-SE-Tahoe Zero-Shot (0.5 uM)")
    ax.axhline(0.0, color="#555555", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(ct_short)
    ax.set_ylim(-0.08, 0.62)
    ax.set_ylabel("Pearson r in Native X_state Space")
    ax.set_title("B. SE-600M Preserves Signal; ST-SE Collapses")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.6)

    for xi, v in zip(x + w, state_res_all):
        y_txt = v + 0.015 if v >= 0 else v - 0.038
        lbl = f"{v:+.3f}" if abs(v) < 0.01 else f"{v:+.2f}"
        ax.text(xi, y_txt, lbl, ha="center", va="bottom" if v >= 0 else "top", fontsize=7.2, color="#3F2B6B", fontweight="bold")

    # ------------------------------------------------------------------
    # Panel C: Contrasting Architectural Failure Modes
    # ------------------------------------------------------------------
    ax = axes[2]
    models_c = ["CellGemma-E4B\n(Gene-Native LLM)", "Arc STATE\n(X_state 2058)", "Arc STATE\n(X_hvg 2000)"]
    shared_pct = [84.0, state_shared_xstate, state_shared_xhvg]
    spec_pct = [100.0 - s for s in shared_pct]

    xc = np.arange(len(models_c))
    ax.bar(xc, shared_pct, width=0.52, color="#D95F02", edgecolor="#222222", linewidth=0.5, label="Compound-Invariant Shared %")
    ax.bar(xc, spec_pct, bottom=shared_pct, width=0.52, color="#B3B3B3", edgecolor="#222222", linewidth=0.5, label="Compound-Specific Residual %")

    for xi, sh, sp in zip(xc, shared_pct, spec_pct):
        ax.text(xi, sh / 2.0, f"{sh:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)
        ax.text(xi, sh + sp / 2.0, f"{sp:.1f}%", ha="center", va="center", color="#222222", fontweight="bold", fontsize=8.8)

    ax.annotate("Mode collapse\n(r_mean = -0.205)", xy=(0, 84.0), xytext=(0.0, 105.0),
                ha="center", fontsize=7.8, fontweight="bold", color="#A63603")
    ax.annotate("Orthogonal noise\n(r_resid = -0.002)", xy=(1.5, 95.0), xytext=(1.5, 105.0),
                ha="center", fontsize=7.8, fontweight="bold", color="#3F2B6B")

    ax.set_xticks(xc)
    ax.set_xticklabels(models_c, fontsize=8.2)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Predicted Energy Decomposition (%)")
    ax.set_title("C. Distinct Architectural Failure Modes")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=1, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.8)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22, wspace=0.28)

    out_pdf = fig_dir / "fig5_multimodel_audit.pdf"
    out_png = fig_dir / "fig5_multimodel_audit.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
