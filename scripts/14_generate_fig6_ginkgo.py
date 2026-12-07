"""Generate Figure 6: Multi-Tissue Replication on GDPx2 (4 Primary Non-Blood Tissues)
and Cross-Assay Audit on GDPx1 (A549 Cancer Cell Line).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    res = json.loads(Path("results/summary_ginkgo_cross_tissue_audit.json").read_text())
    g2_meta = json.loads(Path("benchmarks/gdpx2_primary/splits_and_ceiling.json").read_text())
    g1_meta = json.loads(Path("benchmarks/gdpx1_a549/splits_and_ceiling.json").read_text())

    fig_dir = Path("paper/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.6), gridspec_kw={"width_ratios": [1.18, 1.05]})

    # ------------------------------------------------------------------
    # Panel A: GDPx2 (4 Primary Non-Blood Tissues) & GDPx1 (A549)
    # ------------------------------------------------------------------
    ax = axes[0]
    cpa_k64 = [r for r in res["gdpx2_chemistry_vs_chemcpa"]["by_k"] if r["k_anchors"] == 64][0]
    cg_g2 = res["gdpx2_cellgemma"]
    cg_g1 = res["gdpx1_a549_cellgemma"]
    st_05 = [r for r in res["gdpx2_arc_state"]["st_se_tahoe_by_dose"] if r["dose_uM"] == 0.5]
    st_g2_top50 = float(np.mean([r["centered_top50"] for r in st_05]))
    g2_ceil_mean = float(np.mean([v["lodo_top50"] for v in g2_meta["replicate_noise_ceiling"].values()]))

    labels = [
        "ChemCPA (GDPx2, k=64)\nDirect Primary Training",
        "Tanimoto k-NN (GDPx2, k=64)\n2D Chemical Similarity",
        "Morgan Ridge (GDPx2, k=64)\n2D Chemical Similarity",
        "Arc STATE (GDPx2, 0.5 uM)\nNative X_state Top-50",
        "CellGemma-E4B (GDPx2, L1000)\nZero-Shot Best Decoder",
        "CellGemma-E4B (GDPx2, k=64)\nRetrained Rank Decoder",
        "CellGemma-E4B (GDPx2)\nModel-Centered",
        "CellGemma-E4B (GDPx1 A549)\nCross-Assay Centered",
    ]
    vals = [
        cpa_k64["chemcpa_top50"],
        cpa_k64["tanimoto_knn_top50"],
        cpa_k64["morgan_ridge_top50"],
        st_g2_top50,
        cg_g2["decoders"]["l1000"]["zeroshot_top50_comp"],
        cg_g2["retrained_decoder_k64"]["retrained_decoder_top50_comp"],
        cg_g2["decoders"]["tahoe"]["model_centered_top50_comp"],
        cg_g1["decoders"]["tahoe"]["model_centered_top50_comp"],
    ]
    colors = [
        "#E7298A",
        "#2CA25F",
        "#1B7837",
        "#7570B3",
        "#D95F02",
        "#E68A3E",
        "#F4B183",
        "#8C510A",
    ]
    yp = np.arange(len(labels))
    bars = ax.barh(yp, vals, color=colors, height=0.66, edgecolor="#222222", linewidth=0.5)
    ax.axvline(g2_ceil_mean, color="#1F4E79", linestyle="--", linewidth=1.4, label=f"GDPx2 Replicate Ceiling ({g2_ceil_mean:.3f})")
    ax.axvline(0.0, color="#555555", linewidth=0.8)
    ax.invert_yaxis()
    ax.set_yticks(yp)
    ax.set_yticklabels(labels)
    ax.set_xlim(-0.08, 0.96)
    ax.set_xlabel("Top-50 DE Pearson Δ")
    ax.set_title("A. Second Tissue Audit (GDPx2 Primary) & A549 Cross-Assay")

    for bar, v in zip(bars, vals):
        x_txt = max(v, 0.0) + 0.015
        ax.text(x_txt, bar.get_y() + bar.get_height() / 2.0, f"{v:+.3f}", va="center", ha="left", fontsize=8.3, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC")

    # ------------------------------------------------------------------
    # Panel B: GDPx2 Native X_state Replicate Ceiling vs. Arc STATE
    # ------------------------------------------------------------------
    ax = axes[1]
    cts_order = [
        "human_aortic_smooth_muscle_cells",
        "human_dermal_fibroblast",
        "human_epithelial_melanocytes",
        "human_skeletal_muscle_myoblasts",
    ]
    ct_short = ["Aortic\nSmooth Muscle", "Dermal\nFibroblasts", "Epithelial\nMelanocytes", "Skeletal\nMyoblasts"]
    c_map = res["gdpx2_arc_state"]["x_state_replicate_ceiling"]
    st_map = {r["cell_type"]: r for r in st_05}

    c_top50 = [c_map[c]["x_state_lodo_top50"] for c in cts_order]
    c_all = [c_map[c]["x_state_lodo_all"] for c in cts_order]
    s_all = [st_map[c]["centered_all"] for c in cts_order]

    x = np.arange(len(ct_short))
    w = 0.27
    ax.bar(x - w, c_top50, width=w, color="#2B5C8F", edgecolor="#222222", linewidth=0.5, label="SE-600M Replicate Ceiling (Top-50)")
    ax.bar(x, c_all, width=w, color="#7FB3D5", edgecolor="#222222", linewidth=0.5, label="SE-600M Replicate Ceiling (All 2058)")
    ax.bar(x + w, s_all, width=w, color="#7570B3", edgecolor="#222222", linewidth=0.5, label="ST-SE-Tahoe Zero-Shot (0.5 uM, All)")
    ax.axhline(0.0, color="#555555", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(ct_short)
    ax.set_ylim(-0.05, 1.18)
    ax.set_ylabel("Pearson r in Native X_state Space")
    ax.set_title("B. GDPx2: SE-600M Preserves 0.86-0.93 Signal; ST-SE Collapses")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.6)

    for xi, v in zip(x + w, s_all):
        ax.text(xi, v + 0.02, f"{v:+.3f}", ha="center", va="bottom", fontsize=7.8, color="#3F2B6B", fontweight="bold")

    fig.tight_layout()
    out_pdf = fig_dir / "fig6_cross_tissue_gdpx2_gdpx1.pdf"
    out_png = fig_dir / "fig6_cross_tissue_gdpx2_gdpx1.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
