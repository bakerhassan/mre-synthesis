import os
import glob
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nibabel as nib
from typing import Dict, List, Tuple
from scipy.stats import wilcoxon
from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio
from scripts.analysis.shared import build_dataset_catalog, load_nifti_to_tensor

# ==========================================
# 1. DATA IO (LAZY LOADING)
# ==========================================

def load_nifti_to_tensor(filepath: str, device: torch.device) -> torch.Tensor:
    """Loads a NIfTI file directly to the specified device as (1, 1, D, H, W)."""
    img = nib.load(filepath)
    data = img.get_fdata().astype(np.float32)
    tensor = torch.from_numpy(data.T).unsqueeze(0).unsqueeze(0).to(device)
    return torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)


# ==========================================
# 2. METRICS
# ==========================================

def compute_nrmse(preds: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((preds - target) ** 2)
    rmse = torch.sqrt(mse)
    dynamic_range = torch.amax(target) - torch.amin(target)
    dynamic_range = torch.where(dynamic_range == 0, torch.tensor(1e-8, device=target.device), dynamic_range)
    return (rmse / dynamic_range).item()

def compute_energy_score(samples: torch.Tensor, target: torch.Tensor) -> float:
    """
    Computes the Energy Score (Proper Scoring Rule).
    samples: (K, 1, D, H, W) tensor of K synthetic realizations.
    target: (1, 1, D, H, W) ground truth tensor.
    """
    K = samples.shape[0]
    
    # Term 1: E[ ||X - y||_2 ] (using RMSE as the distance metric)
    term1_distances = torch.sqrt(torch.mean((samples - target)**2, dim=[-1, -2, -3]))
    term1 = torch.mean(term1_distances)
    
    # Term 2: 1/2 E[ ||X - X'||_2 ]
    # Computed using an explicit loop to avoid massive (K, K, D, H, W) memory footprint
    term2 = torch.tensor(0.0, device=samples.device)
    for i in range(K):
        for j in range(K):
            term2 += torch.sqrt(torch.mean((samples[i] - samples[j])**2, dim=[-1, -2, -3]).squeeze())
            
    term2 = 0.5 * term2 / (K * K)
    return (term1 - term2).item()

def add_stat_annotation(ax: plt.Axes, x1: int, x2: int, y: float, h: float, p_val: float) -> None:
    if p_val >= 0.05:
        return
    star = "**" if p_val < 0.002 else "*"
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=1.5, color='black')
    ax.text((x1 + x2) * .5, y + h, star, ha='center', va='bottom', color='black', fontsize=14)

# ==========================================
# 3. EVALUATOR
# ==========================================

class GenerativeMREEvaluator:
    def __init__(self, output_dir: str, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.output_dir = output_dir
        self.device = torch.device(device)
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.ssim = StructuralSimilarityIndexMeasure(data_range=None).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=None).to(self.device)

    def generate_derangement(self, n: int) -> torch.Tensor:
        idx = torch.randperm(n)
        while torch.any(torch.arange(n) == idx):
            idx = torch.randperm(n)
        return idx

    def evaluate_cohort(self, catalog: List[Dict]):
        n_subjects = len(catalog)
        rand_idx = self.generate_derangement(n_subjects).tolist()
        results = []

        print(f"[INFO] Computing metrics for {n_subjects} subjects on {self.device}...")

        for i, subj in enumerate(catalog):
            subj_rand = catalog[rand_idx[i]]
            
            for mod in ['mu', 'dr']:
                # 1. Load Ground Truths
                gt_i = load_nifti_to_tensor(subj[f'{mod}_gt'], self.device)
                gt_rand = load_nifti_to_tensor(subj_rand[f'{mod}_gt'], self.device)
                
                # 2. Load all 10 Synthetics
                syn_paths = subj[f'{mod}_syn']
                syn_all = torch.cat([load_nifti_to_tensor(p, self.device) for p in syn_paths], dim=0) # (10, 1, D, H, W)
                
                # 3. Pick 1 Random Synthetic for point-estimate metrics
                k = np.random.randint(0, 10)
                syn_k = syn_all[k].unsqueeze(0) # (1, 1, D, H, W)

                # --- POINT METRICS (SSIM, PSNR, NRMSE) ---
                # Syn vs GT
                results.append({'Modality': mod, 'Metric': 'SSIM', 'Pairing': 'Syn vs GT', 'Value': self.ssim(syn_k, gt_i).item()})
                results.append({'Modality': mod, 'Metric': 'PSNR', 'Pairing': 'Syn vs GT', 'Value': self.psnr(syn_k, gt_i).item()})
                results.append({'Modality': mod, 'Metric': 'NRMSE', 'Pairing': 'Syn vs GT', 'Value': compute_nrmse(syn_k, gt_i)})
                
                # GT vs GT_rand
                results.append({'Modality': mod, 'Metric': 'SSIM', 'Pairing': 'GT vs GT_rand', 'Value': self.ssim(gt_i, gt_rand).item()})
                results.append({'Modality': mod, 'Metric': 'PSNR', 'Pairing': 'GT vs GT_rand', 'Value': self.psnr(gt_i, gt_rand).item()})
                results.append({'Modality': mod, 'Metric': 'NRMSE', 'Pairing': 'GT vs GT_rand', 'Value': compute_nrmse(gt_i, gt_rand)})
                
                # Syn vs GT_rand
                results.append({'Modality': mod, 'Metric': 'SSIM', 'Pairing': 'Syn vs GT_rand', 'Value': self.ssim(syn_k, gt_rand).item()})
                results.append({'Modality': mod, 'Metric': 'PSNR', 'Pairing': 'Syn vs GT_rand', 'Value': self.psnr(syn_k, gt_rand).item()})
                results.append({'Modality': mod, 'Metric': 'NRMSE', 'Pairing': 'Syn vs GT_rand', 'Value': compute_nrmse(syn_k, gt_rand)})

                # --- ENERGY SCORE (Proper Scoring Rule) ---
                # Uses all 10 synthetics
                results.append({'Modality': mod, 'Metric': 'EnergyScore', 'Pairing': 'Syn vs GT', 
                                'Value': compute_energy_score(syn_all, gt_i)})
                
                # Baseline 1: Syn vs GT_rand (Model vs wrong brain)
                results.append({'Modality': mod, 'Metric': 'EnergyScore', 'Pairing': 'Syn vs GT_rand', 
                                'Value': compute_energy_score(syn_all, gt_rand)})
                
                # Baseline 2: GT vs GT_rand (Deterministic baseline; degenerates to RMSE)
                results.append({'Modality': mod, 'Metric': 'EnergyScore', 'Pairing': 'GT vs GT_rand', 
                                'Value': compute_energy_score(gt_i, gt_rand)})

        df = pd.DataFrame(results)
        self.plot_all(df)

    def plot_all(self, df: pd.DataFrame):
        sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
        
        for mod in ['mu', 'dr']:
            for metric in ['SSIM', 'PSNR', 'NRMSE', 'EnergyScore']:
                self._create_violin_plot(
                    df, mod, metric, 
                    pairings=['GT vs GT_rand', 'Syn vs GT_rand', 'Syn vs GT'], 
                    title=f'{metric} Distribution ({mod.upper()})',
                    filename=f"{mod}_{metric}_violin.png"
                )

    def _create_violin_plot(self, df: pd.DataFrame, mod: str, metric: str, pairings: List[str], title: str, filename: str):
        sub_df = df[(df['Modality'] == mod) & (df['Metric'] == metric)]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.violinplot(data=sub_df, x='Pairing', y='Value', order=pairings, 
                       inner="quartile", palette="muted", ax=ax)
        
        val_0 = sub_df[sub_df['Pairing'] == pairings[0]]['Value'].values 
        val_1 = sub_df[sub_df['Pairing'] == pairings[1]]['Value'].values 
        val_2 = sub_df[sub_df['Pairing'] == pairings[2]]['Value'].values 
        
        # Determine Wilcoxon direction. Lower is better for NRMSE and Energy Score.
        alt_hypothesis = 'less' if metric in ['NRMSE', 'EnergyScore'] else 'greater'

        # Wilcoxon Signed-Rank Test (paired tests)
        _, p_val_0_vs_2 = wilcoxon(val_2, val_0, alternative=alt_hypothesis)
        _, p_val_1_vs_2 = wilcoxon(val_2, val_1, alternative=alt_hypothesis)

        y_max = sub_df['Value'].max()
        y_range = y_max - sub_df['Value'].min()
        h = y_range * 0.05

        add_stat_annotation(ax, 1, 2, y_max + h, h, p_val_1_vs_2)
        add_stat_annotation(ax, 0, 2, y_max + 3*h, h, p_val_0_vs_2)

        ax.set_title(title)
        ax.set_ylabel(metric)
        ax.set_xlabel('')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, filename), dpi=300)
        plt.close(fig)
        print(f"[PLOT] Saved: {filename}")

if __name__ == "__main__":
    ROOT_DATA_DIR = "/lustre/scratch/bakerh/mre_synthetic_complete_dataset/test/" 
    OUTPUT_PLOT_DIR = "./mre_eval_plots"       
    
    catalog = build_dataset_catalog(ROOT_DATA_DIR)
    
    if len(catalog) > 2:
        evaluator = GenerativeMREEvaluator(output_dir=OUTPUT_PLOT_DIR)
        evaluator.evaluate_cohort(catalog)
        print("[INFO] Evaluation complete.")
    else:
        print("[ERROR] Insufficient data. Need at least 3 subjects.")