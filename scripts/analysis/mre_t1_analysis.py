import os
import glob
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
from scipy.stats import wilcoxon, wasserstein_distance, t
from skimage.metrics import normalized_mutual_information

from scripts.analysis.shared import build_dataset_catalog, load_nifti_to_tensor

# ==========================================
# 1. DATA IO (LAZY LOADING)
# ==========================================

# ==========================================
# 2. CROSS-MODALITY & STATISTICAL UTILITIES
# ==========================================

def compute_nmi_3d(img1: torch.Tensor, img2: torch.Tensor, bins: int = 100) -> float:
    """Computes Normalized Mutual Information for 3D tensors."""
    arr1 = img1.detach().cpu().numpy().astype(np.float64)
    arr2 = img2.detach().cpu().numpy().astype(np.float64)
    return normalized_mutual_information(arr1, arr2, bins=bins)

def paired_tost_equivalence(x: np.ndarray, y: np.ndarray, delta: float, alpha: float = 0.05) -> Tuple[bool, float, Tuple[float, float]]:
    """
    Performs a Two One-Sided Tests (TOST) for equivalence on paired samples.
    Returns: (is_equivalent, p_value_max, (ci_lower, ci_upper))
    """
    diff = x - y
    n = len(diff)
    mean_diff = np.mean(diff)
    se_diff = np.std(diff, ddof=1) / np.sqrt(n)
    
    # Degrees of freedom
    df = n - 1
    
    # T-statistics for the two one-sided tests
    t_lower = (mean_diff - (-delta)) / se_diff
    t_upper = (mean_diff - delta) / se_diff
    
    # P-values (we want BOTH to be < alpha to reject non-equivalence)
    p_lower = t.sf(t_lower, df)  # right-tailed
    p_upper = t.cdf(t_upper, df) # left-tailed
    
    p_max = max(p_lower, p_upper)
    
    # 1 - 2*alpha Confidence Interval for the difference
    t_crit = t.ppf(1 - alpha, df)
    ci_lower = mean_diff - t_crit * se_diff
    ci_upper = mean_diff + t_crit * se_diff
    
    is_equivalent = bool(p_max < alpha)
    return is_equivalent, p_max, (ci_lower, ci_upper)

def add_stat_annotation(ax: plt.Axes, x1: int, x2: int, y: float, h: float, p_val: float) -> None:
    if p_val >= 0.05:
        return
    star = "**" if p_val < 0.002 else "*"
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.5, color='black')
    ax.text((x1 + x2) * .5, y + h, star, ha='center', va='bottom', color='black', fontsize=14)

# ==========================================
# 3. EVALUATOR (CROSS-MODALITY FOCUSED)
# ==========================================

class CrossModalityEvaluator:
    def __init__(self, output_dir: str, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.output_dir = output_dir
        self.device = torch.device(device)
        os.makedirs(self.output_dir, exist_ok=True)

    def generate_derangement(self, n: int) -> torch.Tensor:
        idx = torch.randperm(n)
        while torch.any(torch.arange(n) == idx):
            idx = torch.randperm(n)
        return idx

    def evaluate_cohort(self, catalog: List[Dict], equivalence_delta: float = 0.05):
        n_subjects = len(catalog)
        rand_idx = self.generate_derangement(n_subjects).tolist()
        results = []

        print(f"[INFO] Computing Cross-Modality Correlations (NMI) for {n_subjects} subjects...")

        for i, subj in enumerate(catalog):
            subj_rand = catalog[rand_idx[i]]
            t1_i = load_nifti_to_tensor(subj['t1'], self.device)
            
            for mod in ['mu', 'dr']:
                # 1. T1 vs Ground Truth
                gt_i = load_nifti_to_tensor(subj[f'{mod}_gt'], self.device)
                nmi_gt = compute_nmi_3d(t1_i, gt_i)
                
                # 2. T1 vs Random Ground Truth (The Noise Floor)
                gt_rand = load_nifti_to_tensor(subj_rand[f'{mod}_gt'], self.device)
                nmi_rand = compute_nmi_3d(t1_i, gt_rand)
                
                # 3. T1 vs Expected Synthetic (Average over 10 realizations)
                syn_paths = subj[f'{mod}_syn']
                nmi_syn_expected = 0.0
                for p in syn_paths:
                    syn_k = load_nifti_to_tensor(p, self.device)
                    nmi_syn_expected += compute_nmi_3d(t1_i, syn_k)
                nmi_syn_expected /= len(syn_paths)

                results.append({'Modality': mod, 'Pairing': 'T1 vs GT', 'NMI': nmi_gt})
                results.append({'Modality': mod, 'Pairing': 'T1 vs Syn', 'NMI': nmi_syn_expected})
                results.append({'Modality': mod, 'Pairing': 'T1 vs GT_rand', 'NMI': nmi_rand})

        df = pd.DataFrame(results)
        self.plot_and_test(df, equivalence_delta)

    def plot_and_test(self, df: pd.DataFrame, delta: float):
        sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
        pairings = ['T1 vs GT_rand', 'T1 vs Syn', 'T1 vs GT']
        
        for mod in ['mu', 'dr']:
            sub_df = df[df['Modality'] == mod]
            
            val_rand = sub_df[sub_df['Pairing'] == pairings[0]]['NMI'].values 
            val_syn  = sub_df[sub_df['Pairing'] == pairings[1]]['NMI'].values 
            val_gt   = sub_df[sub_df['Pairing'] == pairings[2]]['NMI'].values 
            
            # --- 1. SUPERIORITY TESTING (Wilcoxon Signed-Rank) ---
            # Is Syn significantly better than random?
            _, p_syn_vs_rand = wilcoxon(val_syn, val_rand, alternative='greater')
            # Is GT significantly better than random?
            _, p_gt_vs_rand = wilcoxon(val_gt, val_rand, alternative='greater')

            # --- 2. EQUIVALENCE TESTING (TOST) ---
            is_equiv, p_tost, (ci_low, ci_high) = paired_tost_equivalence(val_syn, val_gt, delta=delta)
            
            # --- 3. DISTRIBUTIONAL DISTANCE (Wasserstein) ---
            w1_dist = wasserstein_distance(val_syn, val_gt)

            # --- PLOTTING ---
            fig, ax = plt.subplots(figsize=(9, 7))
            sns.violinplot(data=sub_df, x='Pairing', y='NMI', order=pairings, 
                           inner="quartile", palette="muted", ax=ax)
            
            y_max = sub_df['NMI'].max()
            h = (y_max - sub_df['NMI'].min()) * 0.05

            # Annotate Superiority
            add_stat_annotation(ax, 1, 2, y_max + h, h, 1.0) # Dummy to create space
            add_stat_annotation(ax, 0, 1, y_max + h, h, p_syn_vs_rand)
            add_stat_annotation(ax, 0, 2, y_max + 3*h, h, p_gt_vs_rand)

            # Annotate Equivalence & Distributional Divergence in Title
            title = (f"Cross-Modality Correlation ({mod.upper()})\n"
                     f"TOST Equivalence ($\\Delta={delta}$): {'Yes' if is_equiv else 'No'} ($p={p_tost:.3f}$)\n"
                     f"Mean Diff 90% CI: [{ci_low:.3f}, {ci_high:.3f}]\n"
                     f"Wasserstein Distance ($W_1$): {w1_dist:.4f}")
            ax.set_title(title, fontsize=12, pad=15)
            ax.set_ylabel("Normalized Mutual Information (NMI)")
            ax.set_xlabel('')
            
            plt.tight_layout()
            filename = f"{mod}_cross_modality_NMI.png"
            plt.savefig(os.path.join(self.output_dir, filename), dpi=300)
            plt.close(fig)
            
            print(f"\n[{mod.upper()}] Statistical Report:")
            print(f"  - Superiority (Syn > Rand): p = {p_syn_vs_rand:.2e}")
            print(f"  - Superiority (GT > Rand): p = {p_gt_vs_rand:.2e}")
            print(f"  - Equivalence (Syn ≈ GT): p_TOST = {p_tost:.3f} | 90% CI: [{ci_low:.3f}, {ci_high:.3f}]")
            print(f"  - Distributional Divergence (W_1): {w1_dist:.4f}")

if __name__ == "__main__":
    ROOT_DATA_DIR = "/lustre/scratch/bakerh/mre_synthetic_complete_dataset/test/" 
    OUTPUT_PLOT_DIR = "./mre_eval_plots"       
    
    catalog = build_dataset_catalog(ROOT_DATA_DIR)
    
    if len(catalog) > 2:
        evaluator = CrossModalityEvaluator(output_dir=OUTPUT_PLOT_DIR)
        # We define equivalence as the NMI differing by no more than +/- 0.05
        evaluator.evaluate_cohort(catalog, equivalence_delta=0.05)
        print("\n[INFO] Cross-modality evaluation complete.")
    else:
        print("[ERROR] Insufficient data. Need at least 3 subjects.")