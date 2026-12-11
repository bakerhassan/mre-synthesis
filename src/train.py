import os
from typing import Any, Dict, List, Optional, Tuple

from src.utils.utils import get_ckpt

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_USE_CUDA_DSA"] = "1"

import hydra
import lightning as L
import rootutils
import torch
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
# ------------------------------------------------------------------------------------ #
# the setup_root above is equivalent to:
# - adding project root dir to PYTHONPATH
#       (so you don't need to force user to install project as a package)
#       (necessary before importing any local modules e.g. `from src import utils`)
# - setting up PROJECT_ROOT environment variable
#       (which is used as a base for paths in "configs/paths/default.yaml")
#       (this way all filepaths are the same no matter where you run the code)
# - loading environment variables from ".env" in root dir
#
# you can remove it if you:
# 1. either install project as a package or move entry files to project root dir
# 2. set `root_dir` to "." in "configs/paths/default.yaml"
#
# more info: https://github.com/ashleve/rootutils
# ------------------------------------------------------------------------------------ #

from src.utils import (
    RankedLogger,
    extras,
    get_metric_value,
    instantiate_callbacks,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)

log = RankedLogger(__name__, rank_zero_only=True)


@task_wrapper
def train(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Trains the model. Can additionally evaluate on a testset, using best weights obtained during
    training.

    This method is wrapped in optional @task_wrapper decorator, that controls the behavior during
    failure. Useful for multiruns, saving info about the crash, etc.

    :param cfg: A DictConfig configuration composed by Hydra.
    :return: A tuple with metrics and dict with all instantiated objects.
    """
    # set seed for random number generators in pytorch, numpy and python.random
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)


    start_fold = cfg.get('start_fold',0)
    num_folds = cfg.get('num_folds',5)
    if start_fold != 0:
        log.info(f'skipping the first {start_fold} fold(s)') 

    # Initialize dictionaries for all metrics
    all_train_metrics = {}
    all_test_metrics = {}

    # base_early_stop_monitor = cfg.callbacks.early_stopping.monitor
    base_model_checkpoint_monitor = cfg.callbacks.model_checkpoint.monitor
    # iterate over folds from start_fold to num_fold
    for fold in range(start_fold, num_folds):  # iterate over folds 
        
        log.info(f"Training Fold {fold+1} of {num_folds}...")
        prefix = f'{fold}/'  # naming of logs
        cfg.data.fold_idx = fold
        cfg.model.prefix = prefix
        # cfg.callbacks.early_stopping.monitor = prefix + base_early_stop_monitor
        cfg.callbacks.model_checkpoint.monitor = prefix + base_model_checkpoint_monitor
        cfg.callbacks.model_checkpoint.dirpath = cfg.trainer.default_root_dir  +'/'+ prefix 

        log.info(f"Fold-{fold+1}: Instantiating datamodule <{cfg.data._target_}>")
        datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

        log.info(f"Fold-{fold+1}: Instantiating model <{cfg.model._target_}>")
        model: LightningModule = hydra.utils.instantiate(cfg.model)

        log.info(f"Fold-{fold+1}: Instantiating callbacks...")
        callbacks: List[Callback] = instantiate_callbacks(cfg.get("callbacks"))

        log.info(f"Fold-{fold+1}: Instantiating loggers...")
        logger: List[Logger] = instantiate_loggers(cfg.get("logger"))

        log.info(f"Fold-{fold+1}: Instantiating trainer <{cfg.trainer._target_}>")
        trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

        object_dict = {
            "cfg": cfg,
            "datamodule": datamodule,
            "model": model,
            "callbacks": callbacks,
            "logger": logger,
            "trainer": trainer,
        }

        if logger:
            log.info(f"Fold-{fold+1}: Logging hyperparameters!")
            log_hyperparameters(object_dict)
        ckpt_path = cfg.get("ckpt_path")
        if ckpt_path is not None:
            ckpt_path = get_ckpt(prefix, ckpt_path,  cfg.get("ckpt_type", "last"))

        # If ckpt_path is still None, handle accordingly
        if ckpt_path is None:
            log.info(f"Fold-{fold + 1}: No checkpoint file found. ckpt_path is set to None.")
        else:
            log.info(f"Fold-{fold + 1}: Checkpoint {ckpt_path} will be loaded!!")

        if cfg.get("train"):
            log.info(f"Fold-{fold+1}: Starting training!")
            trainer.fit(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
        # Update train metrics for the fold
        train_metrics = trainer.callback_metrics
        all_train_metrics = {**all_train_metrics, **train_metrics}

        if cfg.get("test"):
            log.info(f"Fold-{fold+1}: Starting testing!")
            ckpt_path = trainer.checkpoint_callback.best_model_path if not ckpt_path else ckpt_path
            if ckpt_path == "":
                log.warning("Best ckpt not found! Using current weights for testing...")
                ckpt_path = None
            trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
            log.info(f"Best ckpt path: {ckpt_path}")

        # Update test metrics for the fold
        test_metrics = trainer.callback_metrics
        all_test_metrics = {**all_test_metrics, **test_metrics}


    # merge train and test metrics
    metric_dict = {**all_train_metrics, **all_test_metrics}

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    """Main entry point for training.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Optional[float] with optimized metric value.
    """
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    extras(cfg)

    # train the model
    metric_dict, _ = train(cfg)

    # safely retrieve metric value for hydra-based hyperparameter optimization
    metric_value = get_metric_value(
        metric_dict=metric_dict, metric_name=cfg.get("optimized_metric")
    )

    # return optimized metric
    return metric_value


if __name__ == "__main__":
    main()
