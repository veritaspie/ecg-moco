"""
Reference: https://github.com/facebookresearch/moco-v3/blob/main/moco/builder.py
"""

import math
import copy
import torch
import torch.nn as nn
import pytorch_lightning as pl

from vit_1d import ViT
from lr_scheduler_cossineanneal import CosineAnnealingWarmupRestarts

@staticmethod
def _momentum_update(model_q: nn.Module, model_k: nn.Module, m: float):
    with torch.no_grad():
        for p_q, p_k in zip(model_q.parameters(), model_k.parameters()):
            p_k.data.mul_(m).add_(p_q.data, alpha=1 - m)

@staticmethod
def _cosine_momentum(base: float, step: int, max_steps: int) -> float:
    return 1. - (1. - base) * 0.5 * (1. + math.cos(math.pi * step / max_steps))


class Moco_LitModule(pl.LightningModule):
    def __init__(self,
                 momentum: float = 0.996,
                 temperature: float = 0.2,
                 lr: float = 0.03,
                 weight_decay: float = 1e-4,
                 encoder_args: dict = None,
                 scheduler_args: dict = None,
                ):
        super().__init__()
        self.scheduler_args = scheduler_args

        self.momentum = momentum
        self.T = temperature
        self.lr = lr
        self.weight_decay = weight_decay
        
        self.encoder = ViT(**encoder_args)
        self.momentum_encoder = ViT(**encoder_args)

        mlp_dim = 4096
        self._build_projector_and_predictor_mlps(self.encoder.embed_dim, mlp_dim)

        self.init_weights()

        for param_b, param_m in zip(self.encoder.parameters(), self.momentum_encoder.parameters()):
            param_m.data.copy_(param_b.data)  # initialize
            param_m.requires_grad = False

    @torch.no_grad()
    def init_weights(self):
        ### get sinusoidal embedding for initialization
        if not self.encoder.sinusoid_pos_embed:
            self.encoder.sinusoid_pos_embed = True
            pos_embed = self.encoder.get_pos_embed()
            self.encoder.sinusoid_pos_embed = False
            self.encoder.pos_embedding.copy_(pos_embed)  # (1, L, D)

        if self.encoder.use_cls_token:
            nn.init.normal_(self.encoder.cls_token, std=.02)
        
        for name, param in self.named_parameters():
            if (".norm." in name or ".to_patch_embedding.1" in name or ".to_patch_embedding.3" in name) and name.endswith(".weight"):
            ### .1, .3 are LayerNorms in to_patch_embedding
                nn.init.constant_(param, 1.0)
            elif (".norm." in name or ".to_patch_embedding.1" in name or ".to_patch_embedding.3" in name) and name.endswith(".bias"):
                nn.init.constant_(param, 0.0)
            elif name.endswith(".weight"):
                if param.dim() >= 2:
                    nn.init.xavier_uniform_(param)
                else:
                    nn.init.normal_(param, std=0.01)
            elif name.endswith(".bias"):
                nn.init.constant_(param, 0.0)

    def _build_mlp(self, num_layers, input_dim, mlp_dim, output_dim, last_bn=True):
        mlp = []
        for i in range(num_layers):
            dim1 = input_dim if i == 0 else mlp_dim
            dim2 = output_dim if i == num_layers - 1 else mlp_dim

            mlp.append(nn.Linear(dim1, dim2, bias=False))

            if i < num_layers - 1:
                mlp.append(nn.BatchNorm1d(dim2))
                mlp.append(nn.ReLU(inplace=True))
            elif last_bn:
                # follow SimCLR's design: https://github.com/google-research/simclr/blob/master/model_util.py#L157
                # for simplicity, we further removed gamma in BN
                mlp.append(nn.BatchNorm1d(dim2, affine=False))

        return nn.Sequential(*mlp)

    def _build_projector_and_predictor_mlps(self, dim, mlp_dim):
        hidden_dim = self.encoder.fc.weight.shape[1]
        del self.encoder.fc, self.momentum_encoder.fc  # remove original fc layer

        # projectors
        self.encoder.fc = self._build_mlp(3, hidden_dim, mlp_dim, dim)
        self.momentum_encoder.fc = self._build_mlp(3, hidden_dim, mlp_dim, dim)

        # predictor
        self.predictor = self._build_mlp(2, dim, mlp_dim, dim)

    def contrastive_loss(self, q, k):
        # normalize
        q = nn.functional.normalize(q, dim=1)
        k = nn.functional.normalize(k, dim=1)
        # gather all targets
        k = concat_all_gather(k)
        # Einstein sum is more intuitive
        logits = torch.einsum('nc,mc->nm', [q, k]) / self.T
        N = logits.shape[0]  # batch size per GPU
        labels = (torch.arange(N, dtype=torch.long) + N * torch.distributed.get_rank()).cuda()
        return nn.CrossEntropyLoss()(logits, labels) * (2 * self.T)

    def training_step(self, batch, batch_idx):
        x1, x2 = batch['input_aug1'], batch['input_aug2']
        # forward the query encoder
        q1 = self.predictor(self.encoder(x1))
        q2 = self.predictor(self.encoder(x2))

        # forward the key encoder
        with torch.no_grad():
            k1 = self.momentum_encoder(x1)
            k2 = self.momentum_encoder(x2)

        # compute the loss
        loss = self.contrastive_loss(q1, k2) + self.contrastive_loss(q2, k1)

        self.log(f"train_step_loss", loss, prog_bar=True, logger=False, sync_dist=True, on_epoch=False, on_step=True)
        self.log(f"train_loss", loss, prog_bar=True, logger=True, sync_dist=True, on_epoch=True, on_step=False)
        return loss

    def on_train_batch_end(self, *_):
        m = _cosine_momentum(self.momentum, self.global_step, self.trainer.estimated_stepping_batches)
        _momentum_update(self.encoder, self.momentum_encoder, m)

    def validation_step(self, batch, _):
        with torch.no_grad():
            features = self.encoder(batch['input'])
        return {
            "features": features.detach(),
            "labels": batch["label"].detach()
        }

    def configure_optimizers(self):
        lr = self.lr; wd = self.weight_decay
                
        groups = {}
        groups['decay'] = {"lr_scale": 1, "lr": lr, "weight_decay": wd, "params": [], "param_names": [],}
        groups['no_decay'] = {"lr_scale": 1, "lr": lr, "weight_decay": 0.0, "params": [], "param_names": [],}
        
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim == 1 or ".pos_embedding" in name or "_token" in name:
                group_name = 'no_decay'
            else:
                group_name = 'decay'
            groups[group_name]["params"].append(param)
            groups[group_name]["param_names"].append(name)

        param_groups = list(groups.values())
        
        optimizer = torch.optim.AdamW(
            param_groups,
            betas=(0.9, 0.95), ### From MAE (Facebook) Implementation
            eps=1e-8,
        )
        scheduler = CosineAnnealingWarmupRestarts(
            optimizer,
            **self.scheduler_args,
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            }
        }

@torch.no_grad()
def concat_all_gather(tensor):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    """
    tensors_gather = [torch.ones_like(tensor)
                    for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    output = torch.cat(tensors_gather, dim=0)
    return output
