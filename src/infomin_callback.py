import copy
import pytorch_lightning as pl
from moco_dm import MocoECGDataset
import torch
import math
from torch.utils.data import DataLoader, DistributedSampler
from torch.special import digamma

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

'''
Calculates I(v1 ~ aug(x), v2), I(x, y) and I(v1, y) for given augmentation function 
'''
class InfoMinCallback(pl.Callback):
    def __init__(
        self,
        tasks: list[str],
        interval: int = 1,
        augment_fns: list[MocoECGDataset] = [],
        dataset: MocoECGDataset = None,
        names: list[str] = [],
        temperature: float = 0.2,
        k_div: int = 1, 
    ):
        self.tasks = tasks
        self.names = names
        self.interval = interval
        self.augment_fns = augment_fns
        self.temperature = temperature
        self.k_div = k_div
        
        
        self.dataset = copy.deepcopy(dataset)
        
        self.dataset.use_rand_augment = True
        
        assert len(augment_fns) == len(names), \
            f"Number of augmentations {len(augment_fns)} does not match number of tasks {len(tasks)}"
    
    def _build_loader(self, trainer, shuffle: bool = False):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            sampler = DistributedSampler(
                self.dataset,
                num_replicas = trainer.world_size,
                rank         = trainer.global_rank,
                shuffle      = shuffle,
            )
            return DataLoader(
                self.dataset,
                batch_size   = 256,
                num_workers  = 12,
                sampler      = sampler,
                pin_memory   = True,
            )
        return DataLoader(
            self.dataset,
            batch_size   = 256,
            shuffle      = shuffle,
            num_workers  = 12,
            pin_memory   = True,
        )
    
    
    
    @torch.no_grad()
    def on_validation_epoch_end(self, trainer, pl_module):
        if (trainer.current_epoch + 1) % self.interval != 0:
            return
        
        device = pl_module.device
        world_size = trainer.world_size
        
        for name, augment_fn in zip(self.names, self.augment_fns):
            self.dataset.augment_fn = augment_fn
            dataloader = self._build_loader(trainer, shuffle=False)
            
            with torch.no_grad():
                local_z1 = []
                local_labels = []
                
                for batch in dataloader:
                    z1 = pl_module.encoder(batch['input_aug1'].to(device))
                    z2 = pl_module.encoder(batch['input_aug2'].to(device))
                    z1 = torch.nn.functional.normalize(z1, dim=1)
                    z2 = torch.nn.functional.normalize(z2, dim=1)

                    B = z1.size(0)                    
                    global_z2 = concat_all_gather(z2)
                    logits = z1 @ global_z2.T / self.temperature
                    target = torch.arange(B, device=device) + (torch.distributed.get_rank() * B)
                    loss_nce = torch.nn.functional.cross_entropy(logits, target)
                    I_nce = math.log(global_z2.shape[0]) - loss_nce.item()
                    
                    pl_module.log(
                        f"{name}_I_v1v2", I_nce,
                        prog_bar=False, logger=True, on_epoch=True, sync_dist=True,
                    )
                    pl_module.log(
                        f"{name}_I_v1v2_loss", loss_nce,
                        prog_bar=False, logger=True, on_epoch=True, sync_dist=True,
                    )
                    
                    local_z1.append(z1)
                    local_labels.append(batch['label'].to(device))

                local_z1 = torch.cat(local_z1, dim=0)
                local_labels = torch.cat(local_labels, dim=0)

                self.calculate_kl(local_z1, local_labels, name = f"{name}_KL_v1_y", module=pl_module)

        with torch.no_grad():
            local_z = []
            local_labels = []
            
            for batch in dataloader:
                z = pl_module.encoder(batch['input'].to(device))
                z = torch.nn.functional.normalize(z, dim=1)
                
                local_z.append(z)
                local_labels.append(batch['label'].to(device))

            local_z = torch.cat(local_z, dim=0)
            local_labels = torch.cat(local_labels, dim=0)
            self.calculate_kl(local_z, local_labels, name = f"NoAUG_KL_x_y", module=pl_module)

    @torch.no_grad()
    def calculate_kl(self, local_z, local_labels, name="", module=None):
        world_size = torch.distributed.get_world_size() if torch.distributed.is_available() and torch.distributed.is_initialized() else 1
        if world_size > 1:
            z_list = [None] * world_size
            label_list = [None] * world_size
            torch.distributed.all_gather_object(z_list, local_z.cpu())
            torch.distributed.all_gather_object(label_list, local_labels.cpu())
            global_z = torch.cat(z_list, dim=0).to(local_z.device)
            labels = torch.cat(label_list, dim=0).to(local_z.device)
        else:
            global_z = local_z
            labels = local_labels

        dist_local2glob = torch.cdist(local_z, global_z, p=2)
        if world_size >1 :
            dist_list = [None] * world_size
            torch.distributed.all_gather_object(dist_list, dist_local2glob.cpu())
            dist = torch.cat(dist_list, dim=0).to(local_z.device)
        else:
            dist = dist_local2glob
            
        if torch.distributed.get_rank() != 0:
            return
        
        k = self.k_div
        for t, task in enumerate(self.tasks):
            idx_pos = torch.where(labels[:, t] == 1)[0] # (N_pos,)
            idx_neg = torch.where(labels[:, t] == 0)[0] # (N_neg,)
            n, m = len(idx_pos), len(idx_neg)
            if n == 0 or m == 0:
                continue

            dPP = dist[idx_pos][:, idx_pos]
            dPQ = dist[idx_pos][:, idx_neg]
            rho_p = torch.kthvalue(dPP, k + 1, dim=1).values  # k‑th nn to P (of p)
            rho_q = torch.kthvalue(dPQ, k, dim=1).values      # k‑th nn to Q (of p)
            eps   = torch.maximum(rho_p, rho_q)               # (N_pos,) - epsilon ensuring (more than k) P and Q neighbors              

            cP = (dPP <= eps.unsqueeze(1)).sum(1) - 1         # exclude self‑match
            cQ = (dPQ <= eps.unsqueeze(1)).sum(1)

            div = digamma(cP.float()) - digamma(cQ.float())
            div = (div.mean() + math.log(m / (n - 1))).item()
            
            module.log(
                f"{name}_div_{task}", div,
                prog_bar=True, logger=True, on_epoch=True, sync_dist=True, rank_zero_only=True
            )
