import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler
from sklearn.metrics import roc_auc_score
import pytorch_lightning as pl
from functools import partial
from typing import Optional
from lr_scheduler_cossineanneal import CosineAnnealingWarmupRestarts
from pytorch_lightning.callbacks.progress import TQDMProgressBar
from tqdm import tqdm


class FineTuneEvaluator: #
    def __init__(
        self,
        base_encoder,
        dm: pl.LightningDataModule,
        tasks: list[str],
        name: str = "finetune",
        epochs: int = 10,
        lr: float = 1e-4,
        wd: float = 5e-2,             # weight decay
        warmup_epochs: int = 3,       # warmup epochs
        linear_eval: bool = False,    # if True, backbone is frozen & only fc is trained
        use_ddp: bool = False,        # if True, DDP is used
    ):
        self.device = torch.device(f"cuda:{torch.cuda.current_device()}")
        self.tasks = tasks
        self.name = name
        self.epochs = epochs
        self.use_ddp = use_ddp
        
        self.model = self._build_model(base_encoder, len(tasks), linear_eval).to(self.device)
        if self.use_ddp:
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[self.device.index],
                output_device=self.device.index,
                find_unused_parameters=False,
            )
        
        groups = {}
        groups["decay"] = {"lr_scale": 1., "lr": lr, "weight_decay": wd, "params": []}
        groups["no_decay"] = {"lr_scale": 1., "lr": lr, "weight_decay": 0., "params": []}

        if self.use_ddp:
            parameters = self.model.module.fc.named_parameters() if linear_eval else self.model.named_parameters()
        else:
            parameters = self.model.fc.named_parameters() if linear_eval else self.model.named_parameters()
            
        for name, param in parameters:
            if not param.requires_grad:
                continue
            if param.ndim ==1 or "pos_embedding" in name or "_token" in name:
                group_name = "no_decay"
            else:
                group_name = "decay"
            groups[group_name]["params"].append(param)
        
        self.optimizer = torch.optim.AdamW(list(groups.values()))
        self.scheduler = CosineAnnealingWarmupRestarts(
            optimizer=self.optimizer,
            first_cycle_steps  = epochs,
            max_lr = lr,
            min_lr = lr/warmup_epochs,
            warmup_steps= warmup_epochs,
        )
        
        self.crit = nn.BCEWithLogitsLoss()
        
        if self.use_ddp:
            self.train_loader = self._ensure_distributed(dm.train_dataloader())
            self.val_loader   = self._ensure_distributed(dm.val_dataloader(),  shuffle=False)
            self.test_loader  = self._ensure_distributed(dm.test_dataloader(), shuffle=False)
        else:
            self.train_loader = dm.train_dataloader()
            self.val_loader   = dm.val_dataloader()
            self.test_loader  = dm.test_dataloader()
        
    @staticmethod
    def _build_model(base_encoder, n_classes: int, linear_eval: bool):
        """backbone 복사 + fc 교체"""
        model = copy.deepcopy(base_encoder)        # encoder snapshot
        if linear_eval:
            for p in model.parameters():
                p.requires_grad_(False)
        model.fc = nn.Linear(model.embed_dim, n_classes)
        return model

    def _ensure_distributed(self, loader: DataLoader, shuffle: bool = True):
        """Lightning DataLoader → DDP용 DataLoader (Sampler 확보)"""
        if isinstance(loader.sampler, DistributedSampler):
            return loader
        return DataLoader(
            loader.dataset,
            batch_size   = loader.batch_size,
            num_workers  = loader.num_workers,
            pin_memory   = True,
            sampler      = DistributedSampler(loader.dataset, shuffle=shuffle),
        )

    def _run_epoch(self, loader: DataLoader, train: bool):
        self.model.train() if train else self.model.eval()
        
        preds, targets = [], []
        for batch in loader:
            x = batch["input"].float().to(self.device)
            y = batch["label"].float().to(self.device)

            with torch.set_grad_enabled(train):
                logits = self.model(x)
                loss   = self.crit(logits, y)
                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    self.optimizer.step()

            preds.append(torch.sigmoid(logits).detach())
            targets.append(y.detach())

        if train:
            self.scheduler.step()
            return None # skip AUC evaluation.

        if self.use_ddp:
            preds   = self._gather_concat(torch.cat(preds, dim=0)).cpu()
            targets = self._gather_concat(torch.cat(targets, dim=0)).cpu()
            
            aucs = torch.zeros(len(self.tasks), device=self.device)
            if torch.distributed.get_rank() == 0:
                for i in range(len(self.tasks)):
                    aucs[i] = roc_auc_score(targets[:, i], preds[:, i])
            torch.distributed.broadcast(aucs, src=0)
            return aucs.cpu().tolist()
            
        else:
            preds    = torch.cat(preds, dim=0).cpu()
            targets  = torch.cat(targets, dim=0).cpu()

            aucs = torch.zeros(len(self.tasks), device=self.device)
            for i in range(len(self.tasks)):
                aucs[i] = roc_auc_score(targets[:, i], preds[:, i])
            return aucs.cpu().tolist()
        
    @staticmethod
    def _gather_concat(tensor: torch.Tensor):
        world_size  = torch.distributed.get_world_size()
        gather_list = [torch.zeros_like(tensor) for _ in range(world_size)]
        torch.distributed.all_gather(gather_list, tensor)
        return torch.cat(gather_list, dim=0)

    def run(self, pbar: TQDMProgressBar = None):
        if pbar:
            pbar.reset(total=self.epochs)
            pbar.set_description(f"GPU {self.device.index}:{self.name}")
            
        best_auc, best_state, best_epoch = float("-inf"), None, 0
        for epoch in range(self.epochs):
            if self.use_ddp:
                self.train_loader.sampler.set_epoch(epoch)
            self._run_epoch(self.train_loader, train=True)
            val_aucs = self._run_epoch(self.val_loader,  train=False)
            val_auc = sum(val_aucs) / len(val_aucs)  # Macro AUC
            if val_auc > best_auc:
                best_epoch = epoch
                best_auc, best_state = val_auc, copy.deepcopy(self.model.state_dict())
            
            if pbar:
                pbar.update(1)            
                pbar.set_postfix({"auc": f"{val_auc:.3f}", "best auc":f"{best_auc:.3f}", "best epoch": best_epoch})
            
        self.model.load_state_dict(best_state)
        test_aucs = self._run_epoch(self.test_loader, train=False)
        return best_auc, test_aucs, best_epoch


class FineTuneCallback(pl.Callback):
    def __init__(
        self,
        tasks: list[str],
        name: str = "finetune",
        interval: int = 10,
        epochs: int = 10,
        lr: float = 1e-4,
        wd: float = 5e-2,
        warmup_epochs: int = 3, 
        ft_dm: Optional[pl.LightningDataModule] = None,
        linear_eval: bool = False,
        target_rank: int = None, # runs as DDP if target_rank is None
    ):
        
        self.tasks      = tasks
        self.name       = name
        self.interval   = interval
        self.ft_epochs  = epochs
        self.lr         = lr
        self.wd         = wd
        self.warmup_epochs = warmup_epochs
        self.ft_dm      = ft_dm
        self.linear_eval= linear_eval
        self.target_rank = target_rank
        self.use_ddp = target_rank is None
    
    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        if (trainer.global_rank != self.target_rank) and not self.use_ddp:
            return
        epoch = trainer.current_epoch + 1
        if epoch % self.interval != 0:
            self.local_metrics = {}
            return

        evaluator = FineTuneEvaluator(
            base_encoder = pl_module.encoder,
            dm           = self.ft_dm,
            tasks        = self.tasks,
            name         = self.name,
            epochs       = self.ft_epochs,
            lr           = self.lr,
            wd           = self.wd,
            warmup_epochs= self.warmup_epochs,
            linear_eval  = self.linear_eval,
            use_ddp      = self.use_ddp,
        )
        
        if self.use_ddp and trainer.global_rank != 0:
            val_auc, test_aucs, best_epoch = evaluator.run()
        else:
            val_auc, test_aucs, best_epoch = evaluator.run(trainer.eval_pbar)
        del evaluator
        torch.cuda.empty_cache()

        if self.use_ddp:
            if trainer.global_rank == 0:
                pl_module.log_dict({
                    f"{self.name}_val_auc": val_auc,
                    f"{self.name}_best_epoch": best_epoch,
                    f"{self.name}_test_auc": sum(test_aucs) / len(test_aucs),  # Macro AUC
                }, prog_bar=True, rank_zero_only=True, sync_dist=False)
        else:    
            self.local_metrics = {
                f"{self.name}_val_auc": val_auc,
                f"{self.name}_best_epoch": best_epoch,
                f"{self.name}_test_auc": sum(test_aucs) / len(test_aucs),  # Macro AUC
            }


class FineTuneTQDMCallback(pl.Callback):
    def __init__(self):
        super().__init__()
    
    def on_validation_epoch_end(self, trainer, pl_module):
        if not hasattr(trainer, "eval_pbar"):
            trainer.eval_pbar = tqdm(
                total = 1,
                desc = f"GPU {trainer.global_rank}:",
                position= trainer.global_rank,
                leave = False,
            )
    def on_epoch_end(self, trainer, pl_module):
        
        if not hasattr(trainer, "eval_pbar"):
            return
        trainer.eval_pbar.close()
        del trainer.eval_pbar

class FineTuneLogCallback(pl.Callback):
    def __init__(self, world_size):
        self.world_size = world_size

    def on_validation_epoch_end(self, trainer, pl_module):
        trainer.strategy.barrier()

        gathered: list[dict] = [None] * self.world_size
        torch.distributed.all_gather_object(gathered, self._get_local_metrics(trainer))

        if trainer.global_rank == 0:
            global_metrics = {}
            for d in gathered:
                if d:
                    global_metrics.update(d)
            if len(global_metrics) > 0 :
                pl_module.log_dict(
                    global_metrics,
                    prog_bar      = True,
                    rank_zero_only= True,
                    sync_dist     = False,
                )

    def _get_local_metrics(self, trainer):
        local_metrics = {}
        for cb in trainer.callbacks:
            if isinstance(cb, FineTuneCallback):
                local_metrics.update(getattr(cb, "local_metrics", {}))
        return local_metrics
