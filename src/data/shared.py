import torch
import numpy as np
from monai.transforms import (
    LoadImaged, ToTensord, Spacingd, EnsureChannelFirstd, EnsureTyped, Orientationd, 
    SpatialPadd, CenterSpatialCropd, ScaleIntensityRangePercentilesd, Compose, ThresholdIntensityd, LambdaD, 
)



def normalize_percentile(image: torch.Tensor, p1: float, p99: float) -> torch.Tensor:
    image = torch.clamp(image, min=p1, max=p99)
    return (image - p1) / (p99 - p1 + 1e-6)

    
def get_transforms(data, modalities, cropping_dims, rescale_factor, norm_bounds=None):
    # Converted dict_keys to a list to ensure compatibility with all MONAI transforms
    keys = list(data[0].keys()) 
    keys = [k for k in keys if k != "subject_id"]
    print(keys)
    
    spacing_mode = ('bilinear',) * len(modalities) + ("nearest",) if 'label' in keys else ('bilinear',) * len(modalities)
    
    # --- 1. DYNAMIC NORMALIZATION LOGIC ---
    norm_transforms = []
    if norm_bounds:
        for modality in modalities:
            if modality in norm_bounds:
                plow, phigh = norm_bounds[modality]
                norm_transforms.append(
                    LambdaD(keys=modality, func=lambda x, p1=plow, p99=phigh: normalize_percentile(x, p1, p99))
                )

    # --- 2. BASE PREPROCESSING ---
    pipeline = [
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys),
        EnsureTyped(keys=keys),
        Orientationd(keys=keys, axcodes="RAI", allow_missing_keys=True),
        SpatialPadd(keys=keys, spatial_size=cropping_dims, allow_missing_keys=True),
        CenterSpatialCropd(keys=keys, roi_size=cropping_dims),
        ScaleIntensityRangePercentilesd(keys='t1', lower=0, upper=99.75, b_min=0, b_max=1, clip=True, allow_missing_keys=True),
        *norm_transforms,  # Unpacks seamlessly (does nothing if norm_bounds is None/empty)
        Spacingd(keys=keys, pixdim=(rescale_factor, rescale_factor, rescale_factor), mode=spacing_mode)
    ]
    # --- 4. FINAL T1 SCALING & TENSOR CONVERSION ---
    pipeline.extend([
        ThresholdIntensityd(keys=keys, threshold=0.01, above=True, cval=0.0), # ensure background voxels are zero.
        ToTensord(keys=keys),
    ])

    return Compose(pipeline)