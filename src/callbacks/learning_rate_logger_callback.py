from lightning import Callback


class LearningRateLoggerCallback(Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        sync = trainer.world_size > 1
        for idx, optimizer in enumerate(trainer.optimizers):
            for group_idx, param_group in enumerate(optimizer.param_groups):
                lr = param_group['lr']
                # Log each param group's LR separately if needed
                log_name = f"lr/opt{idx}_group{group_idx}"
                pl_module.log(log_name, lr, sync_dist=sync, on_epoch=True, on_step=False)

