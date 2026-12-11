import random
import torch
import torch.nn as nn
from lightning import LightningModule
import torchmetrics
from torchvision.utils import make_grid
import wandb




class VAEModule(LightningModule):
    def __init__(self, prefix, lr, modalities, model, kl_weight=0.0001):
        super().__init__()
        self.save_hyperparameters()
        
        self.prefix = prefix
        self.modalities = modalities
        self.lr = lr
        
        self.kl_weight = kl_weight

        # 3D Variational Autoencoder
        self.model = model
    
        
        # Loss criteria
        self.gan_loss_criterion = nn.BCEWithLogitsLoss()
        
        # Metrics
        self.ssim = torchmetrics.functional.image.structural_similarity_index_measure
        self.psnr = torchmetrics.functional.image.peak_signal_noise_ratio
        self.nrmse = torchmetrics.functional.normalized_root_mean_squared_error

    def forward(self, x):
        return self.model(x)

    def calculate_loss(self, x):
        reconstruction, mu, log_var = self.model(x)

        # Clamp log-variance to avoid exp() overflow/underflow
        log_var = log_var.clamp(min=-10.0, max=10.0)

        # Reconstruction: sum over all non-batch dims, mean over batch
        l1_loss = torch.nn.functional.l1_loss(
            reconstruction, x, reduction='none'
        ).flatten(1).sum(dim=1).mean()

        # KL divergence: sum over all latent dims (works for flat or spatial latents), mean over batch
        kl_loss = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
        kl_loss = kl_loss.flatten(1).sum(dim=1).mean()

        return reconstruction, l1_loss, kl_loss

    def training_step(self, batch, batch_idx):
        modality = random.choice(self.modalities)
        x = batch[modality]
        
        # ----------------------------------------
        # 1. Train Generator (VAE)
        # ----------------------------------------
        
        x_hat, l1_loss, kl_loss = self.calculate_loss(x)
        vae_loss = l1_loss + (self.kl_weight * kl_loss)

        self.log(f'{self.prefix}train/l1_loss', l1_loss, prog_bar=True)
        self.log(f'{self.prefix}train/kl_loss', kl_loss, prog_bar=True)
        
        self.log(f'{self.prefix}train/ssim', self.ssim(x_hat, x), prog_bar=True)
        self.log(f'{self.prefix}train/psnr', self.psnr(x_hat, x), prog_bar=True)
        self.log(f'{self.prefix}train/nrmse', self.nrmse(x_hat, x), prog_bar=True)
        return vae_loss

    def validation_step(self, batch, batch_idx):
        total_loss = 0.
        for modality in self.modalities:
            x = batch[modality]

            x_hat, l1_loss, kl_loss = self.calculate_loss(x)
            loss = l1_loss + (self.kl_weight * kl_loss)
            
            self.log(f'{self.prefix}val/loss_{modality}', loss, on_step=False, on_epoch=True)
            self.log(f'{self.prefix}val/l1_loss_{modality}', l1_loss, on_step=False, on_epoch=True)
            self.log(f'{self.prefix}val/kl_loss_{modality}', kl_loss, on_step=False, on_epoch=True)
            self.log(f'{self.prefix}val/ssim_{modality}', self.ssim(x_hat, x), on_step=False, on_epoch=True)
            self.log(f'{self.prefix}val/psnr_{modality}', self.psnr(x_hat, x), on_step=False, on_epoch=True)
            self.log(f'{self.prefix}val/nrmse_{modality}', self.nrmse(x_hat, x), on_step=False, on_epoch=True)

            total_loss += loss

        if batch_idx == 0:
            self.visualize_predictions(batch)
            
        self.log(f'{self.prefix}val/loss', total_loss / len(self.modalities))

    def visualize_predictions(self, batch):
        for modality in self.modalities:
            x = batch[modality]
            idx = 1
            x_hat, _, _ = self.calculate_loss(x[:idx])
            
            # Compute the absolute error profile map
            abs_diff = torch.abs(x[:idx] - x_hat)

            slices_axial = torch.linspace(0, x.shape[2] - 1, steps=10).long()
            slices_coronal = torch.linspace(0, x.shape[3] - 1, steps=10).long()
            slices_sagittal = torch.linspace(0, x.shape[4] - 1, steps=10).long()

            x = x.cpu()
            x_hat = x_hat.cpu()
            abs_diff = abs_diff.cpu()
            idx = idx - 1
            
            # --- Axial Slice Tensor Extractions ---
            axial_input = x[idx, 0, slices_axial, :, :].rot90(k=3, dims=[1, 2]).unsqueeze(1)
            axial_recon = x_hat[idx, 0, slices_axial, :, :].rot90(k=3, dims=[1, 2]).unsqueeze(1)
            axial_diff  = abs_diff[idx, 0, slices_axial, :, :].rot90(k=3, dims=[1, 2]).unsqueeze(1)

            # --- Coronal Slice Tensor Extractions ---
            coronal_input = x[idx, 0, :, slices_coronal, :].permute(1, 0, 2).rot90(k=3, dims=[1, 2]).unsqueeze(1)
            coronal_recon = x_hat[idx, 0, :, slices_coronal, :].permute(1, 0, 2).rot90(k=3, dims=[1, 2]).unsqueeze(1)
            coronal_diff  = abs_diff[idx, 0, :, slices_coronal, :].permute(1, 0, 2).rot90(k=3, dims=[1, 2]).unsqueeze(1)

            # --- Sagittal Slice Tensor Extractions ---
            sagittal_input = x[idx, 0, :, :, slices_sagittal].permute(2, 0, 1).rot90(k=3, dims=[1, 2]).unsqueeze(1)
            sagittal_recon = x_hat[idx, 0, :, :, slices_sagittal].permute(2, 0, 1).rot90(k=3, dims=[1, 2]).unsqueeze(1)
            sagittal_diff  = abs_diff[idx, 0, :, :, slices_sagittal].permute(2, 0, 1).rot90(k=3, dims=[1, 2]).unsqueeze(1)

            # Concatenate rows sequentially: Row 1 = Input, Row 2 = Recon, Row 3 = Abs Diff
            # Set nrow=10 to lock each state to its own distinct horizontal track
            grid_axial = make_grid(torch.cat([axial_input, axial_recon, axial_diff], dim=0), nrow=10, normalize=True)
            grid_sagittal = make_grid(torch.cat([sagittal_input, sagittal_recon, sagittal_diff], dim=0), nrow=10, normalize=True)
            grid_coronal = make_grid(torch.cat([coronal_input, coronal_recon, coronal_diff], dim=0), nrow=10, normalize=True)
            
            self.logger.experiment.log({
                f"{self.prefix}val/recon_axial": [wandb.Image(grid_axial.permute(1, 2, 0), caption="Top: Input | Mid: Recon | Bottom: Abs Diff")],
                f"{self.prefix}val/recon_sagittal": [wandb.Image(grid_sagittal.permute(1, 2, 0), caption="Top: Input | Mid: Recon | Bottom: Abs Diff")],
                f"{self.prefix}val/recon_coronal": [wandb.Image(grid_coronal.permute(1, 2, 0), caption="Top: Input | Mid: Recon | Bottom: Abs Diff")],
                "epoch": self.current_epoch
            })

    def configure_optimizers(self):
        opt_g = torch.optim.Adam(self.model.parameters(), lr=self.lr)        
        return [opt_g], []

    def update_prefix(self, prefix):
        self.prefix = prefix