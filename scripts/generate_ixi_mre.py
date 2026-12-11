import os
import re
import argparse
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import nibabel as nib
from tqdm import tqdm

# MONAI Imports
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, EnsureTyped,
    Orientationd, SpatialPadd, CenterSpatialCropd,
    ScaleIntensityRangePercentilesd, Spacingd,
    ThresholdIntensityd, ToTensord, Lambdad
)

from src.models.cfm_module import CFMModule


def normalize_percentile(image: torch.Tensor, p1: float, p99: float) -> torch.Tensor:
    image = torch.clamp(image, min=p1, max=p99)
    return (image - p1) / (p99 - p1 + 1e-6)


def get_inference_transforms(keys, cropping_dims=(200, 200, 144), rescale_factor=1.0, norm_bounds=None):
    """
    Constructs the MONAI preprocessing pipeline for inference.
    Filters out non-image keys like 'subject_id' automatically.
    """
    modalities = [k for k in keys if k not in ["subject_id", "t1_meta_dict"]]
    spacing_mode = ('bilinear',) * len(modalities)
    
    # 1. Dynamic Normalization Logic
    norm_transforms = []
    if norm_bounds:
        for modality in modalities:
            if modality in norm_bounds:
                p1, p99 = norm_bounds[modality]
                norm_transforms.append(
                    Lambdad(keys=modality, func=lambda x, p1=p1, p99=p99: normalize_percentile(x, p1, p99))
                )

    # 2. Base Preprocessing & Output Formatting
    pipeline = [
        LoadImaged(keys=modalities),
        EnsureChannelFirstd(keys=modalities),
        EnsureTyped(keys=modalities),
        Orientationd(keys=modalities, axcodes="RAI", allow_missing_keys=True),
        SpatialPadd(keys=modalities, spatial_size=cropping_dims, allow_missing_keys=True),
        CenterSpatialCropd(keys=modalities, roi_size=cropping_dims),
        ScaleIntensityRangePercentilesd(keys='t1', lower=0, upper=99.75, b_min=0, b_max=1, clip=True, allow_missing_keys=True),
        *norm_transforms,  
        Spacingd(keys=modalities, pixdim=(rescale_factor, rescale_factor, rescale_factor), mode=spacing_mode),
        ThresholdIntensityd(keys=modalities, threshold=0.01, above=True, cval=0.0), 
        ToTensord(keys=modalities),
    ]

    return Compose(pipeline)


class FlexibleBrainDataset(Dataset):
    """
    A generic MONAI-integrated dataloader that traverses subject directories.
    It identifies paths, constructs a data dictionary, and applies MONAI transforms.
    """
    def __init__(self, data_dir, t1_prefix="t1_brain", has_gt=False, cropping_dims=(200, 200, 144), rescale_factor=1.0):
        self.data_dir = data_dir
        self.t1_prefix = t1_prefix.lower()
        self.has_gt = has_gt
        self.subjects = []
        
        # Load Percentiles if Ground Truth is expected
        norm_bounds = None
        
        # Traverse the parent directory
        for subj_id in sorted(os.listdir(data_dir)):
            subj_path = os.path.join(data_dir, subj_id)
            if not os.path.isdir(subj_path):
                continue
                
            t1_path, mu_path, dr_path = None, None, None
            
            # Scan files inside the subject folder
            for filename in os.listdir(subj_path):
                lower_filename = filename.lower()
                
                if lower_filename.startswith(self.t1_prefix) and lower_filename.endswith(".nii.gz"):
                    t1_path = os.path.join(subj_path, filename)
                
                if self.has_gt:
                    if lower_filename.startswith("mu") and lower_filename.endswith(".nii.gz"):
                        mu_path = os.path.join(subj_path, filename)
                    elif lower_filename.startswith("dr") and lower_filename.endswith(".nii.gz"):
                        dr_path = os.path.join(subj_path, filename)
                        
            # Store paths in a dictionary to be passed to MONAI
            if t1_path:
                item = {"subject_id": subj_id, "t1": t1_path}
                if self.has_gt and mu_path: item["mu"] = mu_path
                if self.has_gt and dr_path: item["dr"] = dr_path
                self.subjects.append(item)
            else:
                print(f"Warning: No valid T1 found for subject {subj_id}. Skipping.")

        # Initialize MONAI transforms based on discovered keys
        if len(self.subjects) > 0:
            keys = list(self.subjects[0].keys())
            self.transform = get_inference_transforms(
                keys=keys, 
                cropping_dims=cropping_dims, 
                rescale_factor=rescale_factor, 
                norm_bounds=norm_bounds
            )
        else:
            self.transform = None

    def __len__(self):
        return len(self.subjects)

    def __getitem__(self, idx):
        # Pass the dictionary of file paths to MONAI Compose, which will load and preprocess
        return self.transform(self.subjects[idx])


def save_nifti(data_tensor, name, affine, base_parent):
    """Standalone helper to dump tensors to NIfTI into subject-specific folders"""
    subject_id = re.sub(r'_(t1|mu_gt|dr_gt|mu\d+|dr\d+)\.nii\.gz$', '', name)
    save_dir = os.path.join(base_parent, subject_id)
    os.makedirs(save_dir, exist_ok=True)
    clean_filename = name.replace(f"{subject_id}_", "")
    
    data = data_tensor.detach().cpu().float().numpy().squeeze()
    img = nib.Nifti1Image(data, affine)
    nib.save(img, os.path.join(save_dir, clean_filename))


def run_inference(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running inference on device: {device}")

    print(f"Loading model from checkpoint: {args.checkpoint_path}")
    model = CFMModule.load_from_checkpoint(args.checkpoint_path)
    model.to(device)
    model.eval()
    model.freeze()

    # Convert comma-separated string to tuple for cropping dimensions
    crop_dims = tuple(map(int, args.cropping_dims.split(',')))

    dataset = FlexibleBrainDataset(
        data_dir=args.data_dir, 
        t1_prefix=args.t1_prefix, 
        has_gt=args.has_gt,
        cropping_dims=crop_dims,
        rescale_factor=args.rescale_factor
    )
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    print(f'Testing {len(dataset)} subjects started .....')
    
    # with torch.no_grad():
    for batch_idx, batch in enumerate(tqdm(dataloader, desc="Processing Subjects")):
        
        t1 = batch["t1"].to(device)
        B = t1.size(0)
        
        mu_gt = batch.get("mu", None)
        dr_gt = batch.get("dr", None)
        if mu_gt is not None: mu_gt = mu_gt.to(device)
        if dr_gt is not None: dr_gt = dr_gt.to(device)

        # MONAI LoadImaged automatically embeds metadata under "t1_meta_dict"
        affines = batch.get("t1_meta_dict", {}).get("affine", [torch.eye(4)] * B)
        subject_ids = batch.get("subject_id", [f"subj_{batch_idx}_{i}" for i in range(B)])

        for b in range(B):
            subj_id = subject_ids[b]
            affine = affines[b].cpu().float().numpy() if torch.is_tensor(affines[b]) else affines[b]

            t1_single = t1[b:b+1]
            save_nifti(t1_single, f"{subj_id}_t1.nii.gz", affine, args.output_dir)
            
            # Save Ground Truths IF they exist
            if mu_gt is not None and dr_gt is not None:
                save_nifti(mu_gt[b:b+1], f"{subj_id}_mu_gt.nii.gz", affine, args.output_dir)
                save_nifti(dr_gt[b:b+1], f"{subj_id}_dr_gt.nii.gz", affine, args.output_dir)
            
            
            t1_dist = model.vae_t1.model.encode(t1_single)
            z_t1 = model.sample_from_vae(t1_dist, sample=False)

            for i in range(10):
                noise_shape = (z_t1.shape[0], 2 * z_t1.shape[1], z_t1.shape[2], z_t1.shape[3], z_t1.shape[4])
                
                torch.manual_seed(42 + i)
                noise = torch.randn(noise_shape, device=device)  
                
                target_modalities = model.integrate(noise, z_t1)
                
                mid_channel = target_modalities.shape[1] // 2
                mu_pred_embedding = target_modalities[:, :mid_channel]
                dr_pred_embedding = target_modalities[:, mid_channel:]
                
                mu_pred = model.vae_mre.model.decode(mu_pred_embedding)
                dr_pred = model.vae_mre.model.decode(dr_pred_embedding)
                
                save_nifti(model.denormalize(mu_pred, 'mu'), f"{subj_id}_mu{i}.nii.gz", affine, args.output_dir)
                save_nifti(model.denormalize(dr_pred, 'dr'), f"{subj_id}_dr{i}.nii.gz", affine, args.output_dir)
            

if __name__ == "__main__":
    
    #  python3 -m scripts.generate_ixi_mre --checkpoint_path /work/cniel/mre_synthesis2/checkpoints_complete_data/4/last.ckpt --data_dir /lustre/scratch/bakerh/data/ixi_preprocessesed/ --output_dir /lustre/scratch/bakerh/data/ixi_mre_new/
    # python3 -m scripts.generate_ixi_mre --checkpoint_path /work/cniel/mre_synthesis2/checkpoints_complete_data/4/last.ckpt --data_dir /lustre/scratch/bakerh/mci_preprocessed2 --output_dir /lustre/scratch/bakerh/data/mci_mre_new/ --has_gt --t1_prefix t1
    parser = argparse.ArgumentParser(description="Run MRE Synthetic Generation Inference with MONAI Preprocessing")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to the trained .ckpt file")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing the input data directories")
    parser.add_argument("--output_dir", type=str, default="/work/cniel/ixi_mre", help="Base directory to save the NIfTI outputs")
    
    # Dataset Flexibility Arguments
    parser.add_argument("--t1_prefix", type=str, default="t1_brain", help="Prefix for T1 files (e.g., 't1_brain', 'anat')")
    parser.add_argument("--has_gt", action="store_true", help="Flag to indicate if Ground Truth mu/dr maps exist in the dataset")
    parser.add_argument("--cropping_dims", type=str, default="200,200,144", help="Comma-separated spatial dimensions for cropping/padding")
    parser.add_argument("--rescale_factor", type=float, default=1.0, help="Rescale factor for spacing mode")
    
    args = parser.parse_args()
    
    run_inference(args)