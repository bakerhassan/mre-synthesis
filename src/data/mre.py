import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from monai.data import partition_dataset, CacheDataset
from lightning import LightningDataModule


import pandas as pd
from src.data.shared import get_transforms
from src.utils import load_norm_bounds


class MRE3DDataModule(LightningDataModule):
    def __init__(self, data_dir, num_folds=5, fold_idx=0, rescale_factor=1.0,
                 cropping_dims=(128, 128, 128), batch_size=4, num_workers=4, 
                 cache_rate=1.0,modalities=["t1", "mu", "dr"], dry_run=False, seed=42):
        super().__init__()
        self.data_dir = data_dir
        self.num_folds = num_folds
        self.fold_idx = fold_idx
        self.rescale_factor = rescale_factor
        self.cropping_dims = cropping_dims
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cache_rate = cache_rate
        self.dry_run = dry_run
        self.seed = seed
        self.modalities = modalities

        self.val_data, self.train_data = self._split_data(os.path.join(self.data_dir, ""))
        self.test_data = self.val_data
        
        self.norm_bounds = load_norm_bounds(fold_idx)
        print(f'Training, validation and testing: {len(self.train_data)}, {len(self.val_data)}, {len(self.test_data)}')

    def _load_data(self, data_dir):
        subject_dirs = sorted([
            os.path.join(data_dir, d)
            for d in os.listdir(data_dir)
            if os.path.isdir(os.path.join(data_dir, d))
        ])

        data_list = []
        for subject_dir in subject_dirs:
            subject_id = os.path.basename(subject_dir)
            subject = {
                modality: os.path.join(subject_dir, f"{modality}.nii.gz")
                for modality in self.modalities
            }
            if all(os.path.exists(p) for p in subject.values()):
                data_list.append(subject)
            else:
                print(f'{subject_id} is skipped')
            subject["subject_id"] = subject_id
        if self.dry_run:
            data_list = data_list[:20]

        return data_list


    def _split_data(self, data_dir):
        data_list = self._load_data(data_dir)
        folds = partition_dataset(data_list, num_partitions=self.num_folds, shuffle=True, seed=self.seed)
        return folds[self.fold_idx], [item for i, f in enumerate(folds) if i != self.fold_idx for item in f]

    def train_dataloader(self):
        transforms = get_transforms(self.train_data, self.modalities, self.cropping_dims, self.rescale_factor, norm_bounds=self.norm_bounds)
        return DataLoader(CacheDataset(self.train_data, transform=transforms), batch_size=self.batch_size,
                          shuffle=True, num_workers=self.num_workers, pin_memory=True)
    
    # def predict_dataloader(self):
    #     #TODO I am not sure if this is a bad design. I use this method to calculate the stats of the T1 and MRE latent. That's why it calls the training data
    #     transforms = get_transforms(self.train_data, self.modalities, self.cropping_dims, self.rescale_factor, norm_bounds=self.norm_bounds)
    #     return DataLoader(CacheDataset(self.train_data, transform=transforms), batch_size=self.batch_size,
    #                       shuffle=False, num_workers=self.num_workers, pin_memory=True)

    def val_dataloader(self):
        transforms = get_transforms(self.val_data, self.modalities, self.cropping_dims, self.rescale_factor, norm_bounds=self.norm_bounds)
        return DataLoader(CacheDataset(self.val_data, transform=transforms), batch_size=self.batch_size,
                          shuffle=False, num_workers=self.num_workers, pin_memory=True)

    def test_dataloader(self):
        transforms = get_transforms(self.test_data, self.modalities, self.cropping_dims, self.rescale_factor, norm_bounds=self.norm_bounds)
        return DataLoader(CacheDataset(self.test_data, transform=transforms), batch_size=len(self.test_data),
                          shuffle=False, num_workers=self.num_workers, pin_memory=True)
