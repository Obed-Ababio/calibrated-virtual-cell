"""Generate Publication-Grade Vector PDF & High-DPI PNG Figures for the Preprint.

Produces 4 multi-panel figures in `paper/figures/`:
  - `fig1_scaling_and_ceiling.{pdf,png}`
  - `fig2_variance_decomposition.{pdf,png}`
  - `fig3_active_design_and_decoders.{pdf,png}`
  - `fig4_prompt_and_masking_ablations.{pdf,png}`
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def setup_style() -> None:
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
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png")
    plt.close(fig)
    print(f"Saved {out_dir / stem}.{{pdf,png}}")


def main() -> None:
    setup_style()
    res_dir = Path("results")
    out_dir = Path("paper/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    bf16 = json.loads((res_dir / "summary_op3_bf16_with_cellgemma.json").read_text())
    audit = json.loads((res_dir / "summary_op3_noise_and_cliff_audit.json").read_text())
    abl = json.loads((res_dir / "summary_op3_preprint_ablations.json").read_text())
    p_abl = json.loads((res_dir / "summary_op3_prompt_ablations_bf16.json").read_text())

    # =========================================================================
    # FIGURE 1: Calibration Scaling Curve & Per-Cell-Type Donor Noise Ceiling
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.25, 1.0]})

    hs_df = pd.DataFrame(bf16["high_signal_myeloid_cd4_active_q4"])
    hs_rand = hs_df[hs_df["anchor_design"] == "random"]
    seed_df = pd.DataFrame(abl["active_design_20seeds"])
    ks = [8, 16, 32, 64]

    # Plot 20-seed random distribution for Tanimoto k-NN & CellGemma Retrained Decoder
    knn_20 = seed_df[(seed_df["slice"] == "high_signal_myeloid_cd4_active_q4") & (seed_df["method"] == "Tanimoto_kNN_LGR")].sort_values("k_anchors")
    ret_20 = seed_df[(seed_df["slice"] == "high_signal_myeloid_cd4_active_q4") & (seed_df["method"] == "CellGemma_Retrained_RankDecoder")].sort_values("k_anchors")

    ax1.axhline(0.5096, color="#222222", linestyle="--", linewidth=1.4, label="Human Donor Ceiling (2→1 donor: 0.510)")
    ax1.axhline(0.0, color="#999999", linestyle=":", linewidth=0.9)

    # Tanimoto k-NN (20-seed mean + SD ribbon, plus active_chem_only)
    m_knn = knn_20["random_20seed_mean_top50"].to_numpy()
    sd_knn = knn_20["random_20seed_sd_top50"].to_numpy()
    ax1.plot(ks, knn_20["active_chem_only_top50"], "-o", color="#0072B2", linewidth=2.2, markersize=6, label="Tanimoto k-NN (Chem-Diverse Anchors)")
    ax1.plot(ks, m_knn, "--s", color="#56B4E9", linewidth=1.8, markersize=5, label="Tanimoto k-NN (Random, 20-seed mean±SD)")
    ax1.fill_between(ks, m_knn - sd_knn, m_knn + sd_knn, color="#56B4E9", alpha=0.18)

    # CellGemma Retrained Decoder (exact matched 20-seed random mean±SD)
    m_ret = ret_20["random_20seed_mean_top50"].to_numpy()
    sd_ret = ret_20["random_20seed_sd_top50"].to_numpy()
    ax1.plot(ks, m_ret, "-^", color="#D55E00", linewidth=2.0, markersize=5.8, label="CellGemma + Retrained Dec (Random, 20-seed mean±SD)")
    ax1.fill_between(ks, m_ret - sd_ret, m_ret + sd_ret, color="#D55E00", alpha=0.14)

    # Other CellGemma variants across k (fold-reference random design)
    for m_key, label, col, mk in [
        ("CellGemma_CrossTissueSubspace", "CellGemma + Cross-Tissue Subspace (Random)", "#E69F00", "d"),
        ("CellGemma_ZeroShot_ParseDecoder", "CellGemma Parse Decoder (Zero-Shot)", "#009E73", "v"),
        ("CellGemma_ZeroShot_TahoeDecoder", "CellGemma Tahoe Decoder (Zero-Shot)", "#CC79A7", "x"),
    ]:
        sub = hs_rand[hs_rand["method"] == m_key].sort_values("k_anchors")
        ax1.plot(sub["k_anchors"], sub["pearson_delta_top50"], f"-{mk}", color=col, linewidth=1.7, markersize=5.2, label=label)

    ax1.set_title("A. Calibration Scaling on Active Primary Immune Drugs\n(Myeloid & CD4+ T Cells, Top-50 DEGs)", loc="left")
    ax1.set_xlabel("Number of Labeled Primary-Cell Anchor Compounds ($k$)")
    ax1.set_ylabel("Residual Pearson $\\Delta$ (Top-50 DEGs)")
    ax1.set_xticks(ks)
    ax1.set_ylim(-0.22, 0.57)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.5)

    # Panel B: Donor ceiling by cell type
    ceil_dict = audit["donor_noise_ceiling_by_cell_type"]
    cts_sorted = sorted(ceil_dict.keys(), key=lambda c: ceil_dict[c]["donor_2v1_pearson_delta_top50"], reverse=True)
    y_pos = np.arange(len(cts_sorted))
    t50_vals = [ceil_dict[c]["donor_2v1_pearson_delta_top50"] for c in cts_sorted]
    all_vals = [ceil_dict[c]["donor_2v1_pearson_delta_all"] for c in cts_sorted]

    h = 0.36
    bars1 = ax2.barh(y_pos - h / 2, t50_vals, height=h, color="#2B5C8F", label="Top-50 DEGs (2→1 Donor)")
    bars2 = ax2.barh(y_pos + h / 2, all_vals, height=h, color="#8FB3D9", label="All 3,000 Genes (2→1 Donor)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(cts_sorted)
    ax2.invert_yaxis()
    ax2.set_xlabel("Leave-One-Donor-Out Pearson $\\Delta$")
    ax2.set_title("B. Empirical Human Donor Reproducibility\nAcross 6 Primary PBMC Lineages (OP3)", loc="left")
    ax2.set_xlim(0, 0.62)
    for b in bars1:
        ax2.text(b.get_width() + 0.01, b.get_y() + b.get_height() / 2, f"{b.get_width():.2f}", va="center", fontsize=7.8, fontweight="bold")
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    save_both(fig, out_dir, "fig1_scaling_and_ceiling")

    # =========================================================================
    # FIGURE 2: Variance Decomposition (84% Shared Signature vs Drug Residual)
    # =========================================================================
    vd = pd.DataFrame([r for r in abl["variance_decomposition"] if r["decoder"] == "TahoeDecoder" and r["cell_type"] != "OVERALL_POOLED"])
    vd = vd.sort_values("shared_variance_fraction_lfc", ascending=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1))
    x = np.arange(len(vd))
    ct_short = [c.replace("T regulatory cells", "Treg").replace("Myeloid cells", "Myeloid").replace("T cells ", "") for c in vd["cell_type"]]
    sh = vd["shared_variance_fraction_lfc"].to_numpy() * 100.0
    sp = 100.0 - sh

    ax1.bar(x, sh, color="#C44E52", width=0.58, label="Compound-Invariant Shared Signature (Mean: 84.0%)")
    ax1.bar(x, sp, bottom=sh, color="#4C72B0", width=0.58, label="Compound-Specific Residual Variance (Mean: 16.0%)")
    for xi, sv in enumerate(sh):
        ax1.text(xi, sv / 2, f"{sv:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ct_short, rotation=20, ha="right")
    ax1.set_ylabel("Share of Predicted LFC Energy (%)")
    ax1.set_ylim(0, 120)
    ax1.set_title("A. Variance Decomposition of CellGemma Rollouts\n(84.0% Is One Compound-Invariant Signature)", loc="left")
    ax1.legend(loc="upper right", frameon=True, fontsize=7.6)

    w = 0.36
    c_shared = vd["corr_shared_signature_vs_true_mean"].to_numpy()
    c_resid = vd["compound_specific_residual_pearson_top50"].to_numpy()
    ax2.axhline(0.0, color="#666666", linewidth=0.9)
    b_sh = ax2.bar(x - w / 2, c_shared, width=w, color="#C44E52", label="Shared Signature vs. True Mean Response")
    b_re = ax2.bar(x + w / 2, c_resid, width=w, color="#55A868", label="Compound-Specific Residual vs. Truth (Top-50)")
    for b in b_sh:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v - 0.024 if v < 0 else v + 0.008, f"{v:.2f}", ha="center", fontsize=7.2)
    for b in b_re:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.008 if v >= 0 else v - 0.024, f"{v:.2f}", ha="center", fontsize=7.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ct_short, rotation=20, ha="right")
    ax2.set_ylabel("Pearson Correlation ($r$) with Ground Truth")
    ax2.set_ylim(-0.42, 0.14)
    ax2.set_title("B. Mechanistic Origin of Negative Transfer\n(Anti-Correlated Generic Shift + Near-Zero Drug Signal)", loc="left")
    ax2.legend(loc="lower right", frameon=True, fontsize=7.6)

    fig.tight_layout()
    save_both(fig, out_dir, "fig2_variance_decomposition")

    # =========================================================================
    # FIGURE 3: Matched-Budget All-Decoders Comparison & 20-Seed Active Design
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    dec_df = pd.DataFrame(abl["high_signal_k64_all_decoders_and_centered"])
    dec_df = dec_df[~dec_df["method"].str.contains("Stage12Residual")].sort_values("high_signal_pearson_top50", ascending=True)
    name_map = {
        "Morgan_Ridge": "Morgan Ridge (k=64)",
        "Tanimoto_kNN_LGR": "Tanimoto k-NN (k=64)",
        "CellGemma_Retrained_RankDecoder": "CellGemma + Retrained Decoder (k=64)",
        "CellGemma_Centered_l1000Decoder": "CellGemma L1000 (Model-Centered)",
        "CellGemma_Centered_sciplexDecoder": "CellGemma SciPlex (Model-Centered)",
        "CellGemma_ZeroShot_parseDecoder": "CellGemma Parse (Zero-Shot)",
        "CellGemma_Centered_tahoeDecoder": "CellGemma Tahoe (Model-Centered)",
        "CellGemma_Centered_parseDecoder": "CellGemma Parse (Model-Centered)",
        "CellGemma_Centered_emeraldbayDecoder": "CellGemma EmeraldBay (Model-Centered)",
        "CellGemma_ZeroShot_Logit": "CellGemma 2-Step Logit Prior",
        "CellGemma_ZeroShot_l1000Decoder": "CellGemma L1000 (Zero-Shot)",
        "CellGemma_ZeroShot_tahoeDecoder": "CellGemma Tahoe (Zero-Shot)",
        "CellGemma_ZeroShot_emeraldbayDecoder": "CellGemma EmeraldBay (Zero-Shot)",
        "CellGemma_ZeroShot_sciplexDecoder": "CellGemma SciPlex (Zero-Shot)",
    }
    labels_d = [name_map.get(m, m) for m in dec_df["method"]]
    vals_d = dec_df["high_signal_pearson_top50"].to_numpy()
    cols_d = ["#0072B2" if "Morgan" in m or "Tanimoto" in m else ("#D55E00" if "Retrained" in m else ("#E69F00" if "Centered" in m else "#CC79A7")) for m in dec_df["method"]]

    y_d = np.arange(len(dec_df))
    ax1.axvline(0.0, color="#666666", linewidth=0.9)
    ax1.axvline(0.5096, color="#222222", linestyle="--", linewidth=1.2, label="Donor Ceiling (0.510)")
    ax1.barh(y_d, vals_d, color=cols_d, height=0.68)
    for yi, v in enumerate(vals_d):
        ax1.text(v + 0.01 if v >= 0 else v - 0.01, yi, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=7.4)
    ax1.set_yticks(y_d)
    ax1.set_yticklabels(labels_d, fontsize=7.8)
    ax1.set_xlim(-0.24, 0.56)
    ax1.set_xlabel("Top-50 DEG Pearson $\\Delta$ (Active Myeloid & CD4+ T)")
    ax1.set_title("A. Matched-Budget (k=64) & All Pretrained Decoders\n(Even Model-Centered & Retrained Fail to Reach 0.08)", loc="left")
    ax1.legend(loc="lower right", frameon=True)

    # Panel B: 20-seed random distribution vs active_chem_only vs active_chem_bio
    sub_s = seed_df[(seed_df["slice"] == "high_signal_myeloid_cd4_active_q4") & (seed_df["method"] == "Tanimoto_kNN_LGR")].sort_values("k_anchors")
    xk = np.arange(len(ks))
    bw = 0.25
    r_mean = sub_s["random_20seed_mean_top50"].to_numpy()
    r_sd = sub_s["random_20seed_sd_top50"].to_numpy()
    c_only = sub_s["active_chem_only_top50"].to_numpy()
    c_bio = sub_s["active_chem_bio_top50"].to_numpy()

    ax2.bar(xk - bw, r_mean, width=bw, yerr=r_sd, capsize=3.5, color="#999999", label="Random Anchors (20-seed mean ± SD)")
    ax2.bar(xk, c_only, width=bw, color="#0072B2", label="Chem-Diverse LogDet (No CellGemma)")
    ax2.bar(xk + bw, c_bio, width=bw, color="#D55E00", label="Chem + CellGemma Joint LogDet")
    for i, n_win in enumerate(sub_s["seeds_beaten_by_chem_only_out_of_20"]):
        ax2.text(xk[i], c_only[i] + 0.008, f"{n_win}/20", ha="center", fontsize=7.3, fontweight="bold", color="#0072B2")
    ax2.set_xticks(xk)
    ax2.set_xticklabels([f"k = {k}" for k in ks])
    ax2.set_ylim(0, 0.38)
    ax2.set_ylabel("Tanimoto k-NN Top-50 Pearson $\\Delta$")
    ax2.set_title("B. Anchor Design Stability Across 20 Random Seeds\n(Fraction of Random Draws Beaten by Chem-Diverse)", loc="left")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.6)

    fig.tight_layout()
    save_both(fig, out_dir, "fig3_active_design_and_decoders")

    # =========================================================================
    # FIGURE 4: Input-Prompt Ablations & Output Housekeeping Masking
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.24})

    pa_df = pd.DataFrame(p_abl["prompt_ablation_summary"])
    v_labels = {
        "baseline_parse_1uM": "Baseline (Parse MeanGlobal, 1 µM)",
        "tahoe_matched": "Tahoe MeanGlobal + Tahoe Dec (1 µM)",
        "sciplex_matched": "SciPlex MeanGlobal + SciPlex Dec (1 µM)",
        "op3_fold_mean_global": "True Out-of-Fold OP3 MeanGlobal (1 µM)",
        "clean_source_no_mt_rp": "Source Stripped of MT-*/RP* + OP3 MeanGlobal",
        "high_dose_10uM": "High-Dose Prompt (10 µM) + Tahoe Dec",
    }
    yp = np.arange(len(pa_df))
    h = 0.25
    u_vals = pa_df["matched_decoder_uncentered_top50"].to_numpy()
    s_vals = pa_df["stage12_residual_only_top50"].to_numpy()
    c_vals = pa_df["model_centered_drug_specific_top50"].to_numpy()

    ax1.axvline(0.0, color="#666666", linewidth=0.9)
    ax1.axvline(0.3471, color="#0072B2", linestyle="--", linewidth=1.3, label="Tanimoto k-NN (k=64: 0.347)")
    ax1.barh(yp - h, u_vals, height=h, color="#CC79A7", label="Matched Decoder (Uncentered)")
    ax1.barh(yp, s_vals, height=h, color="#E69F00", label="Stage 1+2 Residual-Only (Max: +0.121)")
    ax1.barh(yp + h, c_vals, height=h, color="#009E73", label="Drug-Specific Signal (Model-Centered)")
    for yi, (sv, cv) in enumerate(zip(s_vals, c_vals)):
        ax1.text(sv + 0.007, yi, f"{sv:+.3f}", va="center", ha="left", fontsize=6.8, color="#8A5A00")
        ax1.text(cv + 0.007 if cv >= 0 else cv - 0.007, yi + h, f"{cv:+.3f}", va="center", ha="left" if cv >= 0 else "right", fontsize=7.0, fontweight="bold")
    ax1.set_yticks(yp)
    ax1.set_yticklabels([v_labels.get(v, v) for v in pa_df["prompt_variant"]], fontsize=7.9)
    ax1.set_ylim(len(pa_df) - 0.15, -1.75)
    ax1.set_xlim(-0.25, 0.43)
    ax1.set_xlabel("Top-50 DEG Pearson $\\Delta$ (Active Myeloid & CD4+ T)")
    ax1.set_title("A. Input Prompt & Baseline Ablations (bfloat16)\n(Residual-Only Max +0.121; Centered Collapses to +0.027)", loc="left")
    ax1.legend(loc="upper right", frameon=True, fontsize=6.9)

    # Panel B: Output MT-*/RP* Masking Ablation
    mk_df = pd.DataFrame(abl["housekeeping_masking_ablation_k64_high_signal"])
    regimes = ["unfiltered_all_3000", "mask_MT_only", "mask_MT_and_Ribosomal"]
    reg_labels = ["All 3,000\nGenes", "Mask MT-*\n(2,987 Genes)", "Mask MT-* &\nRibosomal (2,862)"]
    xm = np.arange(len(regimes))
    mw = 0.20

    for j, (m_key, lbl, col) in enumerate([
        ("Tanimoto_kNN_LGR", "Tanimoto k-NN (k=64)", "#0072B2"),
        ("CellGemma_Retrained_RankDecoder", "CellGemma Retrained (k=64)", "#D55E00"),
        ("CellGemma_Centered_TahoeDecoder", "CellGemma Tahoe (Centered)", "#E69F00"),
        ("CellGemma_ZeroShot_ParseDecoder", "CellGemma Parse (Zero-Shot)", "#009E73"),
    ]):
        vals_m = [float(mk_df[(mk_df["filter_regime"] == rg) & (mk_df["method"] == m_key)]["high_signal_pearson_top50"].iloc[0]) for rg in regimes]
        bars = ax2.bar(xm + (j - 1.5) * mw, vals_m, width=mw, color=col, label=lbl)
        for b in bars:
            vh = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, max(vh, 0.0) + 0.008, f"{vh:.2f}", ha="center", fontsize=6.8)

    ax2.axhline(0.0, color="#666666", linewidth=0.8)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(reg_labels)
    ax2.set_ylim(-0.05, 0.48)
    ax2.set_ylabel("Top-50 DEG Pearson $\\Delta$")
    ax2.set_title("B. Pre-Decoding Housekeeping Masking\n(Removing 23% MT/RP Spam Fails to Rescue Signal)", loc="left")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.2)

    fig.tight_layout()
    save_both(fig, out_dir, "fig4_prompt_and_masking_ablations")


if __name__ == "__main__":
    main()
