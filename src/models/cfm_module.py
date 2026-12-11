import torch
import re
import os
import scipy.io
import pandas as pd
import numpy as np
import nibabel as nib

import torchdiffeq
import wandb
import time


import torch.nn.functional as F
import torch.nn as nn
from lightning import LightningModule

import matplotlib.pyplot as plt
from torchcfm.conditional_flow_matching import *
import matplotlib.colors as mcolors


from torchmetrics.functional import structural_similarity_index_measure as ssim
from torchmetrics.functional.image import peak_signal_noise_ratio as psnr
from torchmetrics.functional import normalized_root_mean_squared_error as nrmse


from src.models.vae_module import VAEModule
from src.utils import load_norm_bounds


class CFMModule(LightningModule):
    def __init__(self, vae_t1_checkpoint, vae_mre_checkpoint, model, lr, sigma_min, prefix, weight_decay=0):
        super().__init__()
        self.save_hyperparameters()
        self.vae_t1 = VAEModule.load_from_checkpoint(
            vae_t1_checkpoint + f'/{prefix}/last.ckpt', 
            strict=True
        )

        self.vae_mre = VAEModule.load_from_checkpoint(
            vae_mre_checkpoint + f'/{prefix}/last.ckpt', 
            strict=True
        )
        self.vae_t1.eval()
        self.vae_mre.eval()
        self.vae_t1.freeze()
        self.vae_mre.freeze()
        
        self.weight_decay = weight_decay
        self.lr = lr
        self.FM = ConditionalFlowMatcher(sigma=sigma_min)

        # Colormap for stiffness (mu) using the given mat file for stiffness map
        self.dr_colormap = plt.get_cmap('hot')  # Assuming a viridis colormap for stiffness
        mat_data = scipy.io.loadmat('./data/mre_colormaps.mat')
        self.mu_colormap = mcolors.ListedColormap(mat_data['stiff_color'])
        self.model = model
        self.prefix = prefix
        
        self.percentiles = load_norm_bounds(fold_idx=prefix[:-1])

        
    def sample_from_vae(self, vae_output, sample=True):
        """
        Handles MONAI AutoencoderKL tuple outputs safely.
        vae_output: Tuple containing (z_mu, z_log_var)
        sample: If True, uses the reparameterization trick. If False, returns the mean.
        """
        z_mu, z_logvar = vae_output
        
        if not sample:
            return z_mu
            
        # Standard VAE stochastic sampling: z = mu + exp(0.5 * logvar) * epsilon
        eps = torch.randn_like(z_mu)
        return z_mu + torch.exp(0.5 * z_logvar) * eps


    def configure_optimizers(self):
        # Optimizer for the flow model
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=self.trainer.max_epochs, 
            eta_min=self.lr * 0.01
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1
            }
        }


    def training_step(self, batch, batch_index):
                
        t1, mu_gt, dr_gt = batch["t1"], batch["mu"], batch["dr"]

        # 0. Extract raw distribution parameters for logging/sampling
        # MONAI outputs a tuple: (mean, log_variance)
        t1_dist = self.vae_t1.model.encode(t1)
        mu_dist = self.vae_mre.model.encode(mu_gt)
        dr_dist = self.vae_mre.model.encode(dr_gt)

        # 1. Process clean latent means (sample=False) for the flow matcher
        z_t1 = self.sample_from_vae(t1_dist, sample=False)
        z_mu = self.sample_from_vae(mu_dist, sample=False)
        z_dr = self.sample_from_vae(dr_dist, sample=False)

        with torch.no_grad():
            # Existing radius calculations
            natural_radius_t1 = torch.norm(z_t1, p=2, dim=1).mean()
            natural_radius_mu = torch.norm(z_mu, p=2, dim=1).mean()
            natural_radius_dr = torch.norm(z_dr, p=2, dim=1).mean()
            
            self.log(f'{self.prefix}train/latent_radius_t1', natural_radius_t1, on_step=True, on_epoch=False)
            self.log(f'{self.prefix}train/latent_radius_mu', natural_radius_mu, on_step=True, on_epoch=False)
            self.log(f'{self.prefix}train/latent_radius_dr', natural_radius_dr, on_step=True, on_epoch=False)

            # --- NEW: Extract and log distribution metrics ---
            # Extract absolute mean magnitude across all dimensions
            avg_mu_t1 = t1_dist[0].abs().mean()
            avg_mu_mu = mu_dist[0].abs().mean()
            avg_mu_dr = dr_dist[0].abs().mean()

            # Convert log_variance to true variance: var = exp(log_var)
            avg_var_t1 = torch.exp(t1_dist[1]).mean()
            avg_var_mu = torch.exp(mu_dist[1]).mean()
            avg_var_dr = torch.exp(dr_dist[1]).mean()

            # Log estimated mu magnitudes
            self.log(f'{self.prefix}train/vae_mu_t1', avg_mu_t1, on_step=True, on_epoch=False)
            self.log(f'{self.prefix}train/vae_mu_mu', avg_mu_mu, on_step=True, on_epoch=False)
            self.log(f'{self.prefix}train/vae_mu_dr', avg_mu_dr, on_step=True, on_epoch=False)

            # Log estimated channel variances
            self.log(f'{self.prefix}train/vae_var_t1', avg_var_t1, on_step=True, on_epoch=False)
            self.log(f'{self.prefix}train/vae_var_mu', avg_var_mu, on_step=True, on_epoch=False)
            self.log(f'{self.prefix}train/vae_var_dr', avg_var_dr, on_step=True, on_epoch=False)
        
        # 2. Map boundary trajectories
        x1 = torch.cat([z_mu, z_dr], dim=1)
        x0 = torch.randn_like(x1, device=self.device)
        # 3. Clean time sampling path across the continuous interval
        t = torch.rand(x0.shape[0], device=self.device)

        # 4. Extract location and trajectory velocity vectors
        t, xt, ut = self.FM.sample_location_and_conditional_flow(x0, x1, t=t)
    

        # 5. Continuous velocity field pass
        vt = self.model(xt, t,condition=z_t1)

        # 6. Loss Optimization via Huber to handle subtle regression boundaries
        loss = F.mse_loss(vt, ut, reduction='mean')

        self.log(f'{self.prefix}train/loss', loss, prog_bar=True)
        return loss


    def integrate(self, x_0,condition=None):
        """
        Integrates across the continuous domain velocity field to map 
        the structural T1 baseline directly into MRE target parameters.
        """
        def lambda_function(t, state):
            vt = self.model(state, t,condition=condition)
            return vt
        
        target_modality = torchdiffeq.odeint(
            lambda_function,
            x_0,
            torch.linspace(0, 1, 50, device=self.device),
            atol=1e-4,
            rtol=1e-4,
            method='euler'
        )[-1]

        return target_modality


    def validation_step(self, batch):
        
        self.perform_validation_step(batch,'val')
        
    def perform_validation_step(self,batch,tag):
        
        t1, mu_gt, dr_gt = batch["t1"], batch["mu"], batch["dr"]

        # 1. Deterministic source distribution mapping for clean evaluations
        z_t1_mean = self.sample_from_vae(self.vae_t1.model.encode(t1), sample=False)
        
        
        # x0 = torch.cat([z_t1_mean, z_t1_mean], dim=1)
        
        shape = z_t1_mean.shape
        x0 = torch.randn(size=(shape[0],2*shape[1],shape[2],shape[3],shape[4]),device=self.device)
        # 2. Target Field Integration
        target_modalities = self.integrate(x0,condition=z_t1_mean)
        
        # 3. Channel Restructuring
        mid_channel = target_modalities.shape[1] // 2
        mu_pred_embedding = target_modalities[:, :mid_channel]
        dr_pred_embedding = target_modalities[:, mid_channel:]
        
        # 4. Continuous Decoder Transformation
        mu_pred = self.vae_mre.model.decode(mu_pred_embedding)
        dr_pred = self.vae_mre.model.decode(dr_pred_embedding)

        # 5. Image Space Metric Evaluations
        psnr_mu = psnr(mu_pred, mu_gt)
        ssim_mu = ssim(mu_pred, mu_gt)
        nrmse_mu = nrmse(mu_pred, mu_gt)
        
        psnr_dr = psnr(dr_pred, dr_gt)
        ssim_dr = ssim(dr_pred, dr_gt)
        nrmse_dr = nrmse(dr_pred, dr_gt)
        
        val_loss = F.mse_loss(dr_pred, dr_gt) + F.mse_loss(mu_pred, mu_gt)
        
        # 6. Logs Dispatch
        self.log(f'{self.prefix}{tag}/psnr_mu', psnr_mu)
        self.log(f'{self.prefix}{tag}/ssim_mu', ssim_mu)
        self.log(f'{self.prefix}{tag}/nrmse_mu', nrmse_mu)
        self.log(f'{self.prefix}{tag}/psnr_dr', psnr_dr)
        self.log(f'{self.prefix}{tag}/ssim_dr', ssim_dr)
        self.log(f'{self.prefix}{tag}/nrmse_dr', nrmse_dr)
        self.log(f"{self.prefix}{tag}/loss", val_loss)
        
        self.log_volume_grid(t1, dr_gt, mu_gt, mu_pred.unsqueeze(0), dr_pred.unsqueeze(0), tag=tag)
    
    def denormalize(self,data, modality):
        if modality is None:
            return data
        p1, p99 = self.percentiles[modality]
        data = data * (p99 - p1) + p1
        return data
        
     
    def process_slices(self, t1, gt, gens, colormap, slice_indices, plane, modality):
        """
        Process T1, GT, and multiple Generated slices into one grid figure with per-slice colorbars.
        Rows: T1, GT, each generated sample, Mean of Generations, Variance of Generations.
        Cols: different slice indices
        """
        t1 = self.denormalize(t1, None)        # [D,H,W]
        gt = self.denormalize(gt, modality)    # [D,H,W]
        gens_denorm = self.denormalize(gens, modality)  # [K,D,H,W]

        num_slices = len(slice_indices)
        num_gens = gens_denorm.shape[0]

        # Calculate Mean and Variance across the K generated samples
        gens_mean = gens_denorm.mean(dim=0)  # [D,H,W]
        gens_variance = (t1 > 1e-5) * gens_denorm.std(dim=0) # [D,H,W]

        # 4 extra rows for GT, Mean, Variance
        fig, axes = plt.subplots(2 + num_gens + 2, num_slices, figsize=(4*num_slices, 4*(2+num_gens + 2)))
        if num_slices == 1:
            axes = axes[:, None]

        # Build the list of rows to plot
        rows = [('T1', t1, 'gray'), 
                ('GT', gt, colormap)] 
        # Add individual generated samples
        rows.extend([(f'Gen{i+1}', gens_denorm[i], colormap) for i in range(num_gens)])
        # Add Mean and Variance rows
        rows.extend([('Mean', gens_mean, colormap),
                     ('Variance', gens_variance, 'magma')])

        for row, (label, data, cmap) in enumerate(rows):
            for col, s in enumerate(slice_indices):
                # Slicing logic
                if plane == 'axial':
                    sliced = data[s]
                elif plane == 'sagittal':
                    sliced = data[:, s]
                elif plane == 'coronal':
                    sliced = data[..., s]

                data_np = sliced.cpu().float().numpy()
                if label == 'Variance':
                    # Variance should have its own scale (usually starts at 0)
                    vmin, vmax = data_np.min(), data_np.max()
                else:
                    vmin, vmax = data.cpu().float().numpy().min(), data.cpu().float().numpy().max()

                im = axes[row, col].imshow(np.rot90(data_np, k=3), cmap=cmap, vmin=vmin, vmax=vmax)
                axes[row, col].axis("off")
                
                # Add colorbar for GT, Gen, Mean, and Var rows
                if row > 0:
                    fig.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)

        plt.tight_layout()
        return fig


    def log_volume_grid(self, t1, dr, mu, generated_mu, generated_dr, tag="val/recon_grid"):
        B, _, D, H, W = t1.shape
        t1 = t1[0, 0]  # single subject T1
        mu = mu[0, 0]
        dr = dr[0, 0]
        gens_mu = generated_mu[0].squeeze(dim=1)  # [K,D,H,W], keep all generated samples
        gens_dr = generated_dr[0].squeeze(dim=1)
        slice_indices = {
            'axial': torch.linspace(40, D - 40, 5, device=self.device).long(),
            'sagittal': torch.linspace(40, H - 40, 5, device=self.device).long(),
            'coronal': torch.linspace(20, W - 20, 5, device=self.device).long()
        }

        for plane, slices in slice_indices.items():
            fig_mu = self.process_slices(t1, mu, gens_mu, self.mu_colormap, slices, plane, 'mu')
            self.logger.experiment.log({f"{self.prefix}{tag}/mu_{plane}": wandb.Image(fig_mu)})
            plt.close(fig_mu)

            fig_dr = self.process_slices(t1, dr, gens_dr, self.dr_colormap, slices, plane, 'dr')
            self.logger.experiment.log({f"{self.prefix}{tag}/dr_{plane}": wandb.Image(fig_dr)})
            plt.close(fig_dr)

    def test_step(self, batch, batch_idx):
        
            t1, mu_gt, dr_gt = batch["t1"], batch["mu"], batch["dr"]
            B = t1.size(0)
            affines = batch.get("t1_meta_dict", {}).get("affine", [torch.eye(4)] * B)

            print(f'Testing {B} subjects started .....')
            subject_ids = batch["subject_id"]
            times = []
            for b in range(B):
                subj_id = subject_ids[b]
                print(f'------- Processing Subject: {subject_ids} -------')
                affine = affines[b].cpu().float().numpy() if torch.is_tensor(affines[b]) else affines[b]

                # Generate 5 samples for this subject
                subject_aligned_metrics = []
                t1_single = t1[b:b+1]
                mu_gt_single = mu_gt[b:b+1]
                dr_gt_single = dr_gt[b:b+1]
                
                self._save_nifti(t1_single, f"{subj_id}_t1.nii.gz", affine)
                self._save_nifti(self.denormalize(mu_gt_single,'mu'), f"{subj_id}_mu_gt.nii.gz", affine)
                self._save_nifti(self.denormalize(dr_gt_single,'dr'), f"{subj_id}_dr_gt.nii.gz", affine)

                    # 1. Encode T1
                t1_dist = self.vae_t1.model.encode(t1_single)
                z_t1 = self.sample_from_vae(t1_dist, sample=False)
                for _ in range(10):
                    start = time.time()
                    torch.manual_seed(42 + _)
                    # 2. Add noise
                    noise = torch.randn_like(z_t1)
                    # noise = torch.cat([noise, z_t1], dim=1)
                    noise = torch.randn((z_t1.shape[0], 2*z_t1.shape[1],  z_t1.shape[2], z_t1.shape[3],z_t1.shape[4]),device=self.device)  
                    # 3. Integrate and split
                    target_modalities = self.integrate(noise, z_t1)
                    
                    mid_channel = target_modalities.shape[1] // 2
                    mu_pred_embedding = target_modalities[:, :mid_channel]
                    dr_pred_embedding = target_modalities[:, mid_channel:]
                    
                    # 4. Continuous Decoder Transformation
                    mu_pred = self.vae_mre.model.decode(mu_pred_embedding)
                    dr_pred = self.vae_mre.model.decode(dr_pred_embedding)
                    mu_pred = self.vae_mre.model.decode(mu_pred_embedding)
                    dr_pred = self.vae_mre.model.decode(dr_pred_embedding)
                    end = time.time()
                    processing_time = (end - start)
                    times.append(processing_time)
                    # Save generated outputs for misaligned comparison later
                    subject_aligned_metrics.append((mu_pred.detach(), dr_pred.detach()))
                    self._save_nifti(self.denormalize(mu_pred,'mu'), f"{subj_id}_mu{_}.nii.gz", affine)
                    self._save_nifti(self.denormalize(dr_pred, 'dr'), f"{subj_id}_dr{_}.nii.gz", affine)
                    
                # ----- Visualization --------
                mu_gen = torch.cat([x[0] for x in subject_aligned_metrics],dim=1)
                dr_gen = torch.stack([x[1] for x in subject_aligned_metrics],dim=1)
                self.log_volume_grid(t1_single,dr_gt_single,mu_gt_single,mu_gen,dr_gen,tag='test/generated')

                
            print(f'Average time for generating MRE image is: {np.mean(times)} seconds')
            return None


    def _save_nifti(self, data_tensor, name, affine):
            """Helper to dump tensors to NIfTI into subject-specific folders"""
            base_parent = f"/lustre/scratch/bakerh/mre_synthetic_complete_dataset/test/{self.prefix}/"
            
            # 1. Extract the subject ID using our safe regex
            subject_id = re.sub(r'_(t1|mu_gt|dr_gt|mu\d+|dr\d+)\.nii\.gz$', '', name)
            
            # 2. Create the folder
            save_dir = os.path.join(base_parent, subject_id)
            os.makedirs(save_dir, exist_ok=True)
            
            # 3. Create the clean filename by removing the "SubjectID_" prefix
            # Example: "CODEX_101_mu0.nii.gz" -> "mu0.nii.gz"
            clean_filename = name.replace(f"{subject_id}_", "")
            
            # 4. Process and save using the clean filename
            data = data_tensor.detach().cpu().float().numpy().squeeze()
            img = nib.Nifti1Image(data, affine)
            nib.save(img, os.path.join(save_dir, clean_filename))
            
   
    def update_prefix(self,prefix):
        self.prefix = prefix
