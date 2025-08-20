"""
modified version of katsura-jp's integration of cosine annealing with warmup
https://github.com/katsura-jp/pytorch-cosine-annealing-with-warmup/blob/master/cosine_annealing_warmup/scheduler.py

- modified to support layer-wise (decaying) learning rate
- "lr_scale" parameter is expected to be set in optimizer's param_groups
"""


import math
import torch
from torch.optim.lr_scheduler import _LRScheduler

class CosineAnnealingWarmupRestarts(_LRScheduler):
    """
        optimizer (Optimizer): Wrapped optimizer.
        first_cycle_steps (int): First cycle step size.
        cycle_mult(float): Cycle steps magnification. Default: -1.
        max_lr(float): First cycle's max learning rate. Default: 0.1.
        min_lr(float): Min learning rate. Default: 0.001.
        warmup_steps(int): Linear warmup step size. Default: 0.
        gamma(float): Decrease rate of max learning rate by cycle. Default: 1.
        last_epoch (int): The index of last epoch. Default: -1.
    """
    
    def __init__(self,
                 optimizer : torch.optim.Optimizer,
                 first_cycle_steps : int,
                 cycle_mult : float = 1.,
                 max_lr : float = 0.1,
                 min_lr : float = 0.001,
                 warmup_steps : int = 0,
                 gamma : float = 1.,
                 last_epoch : int = -1
        ):
        assert warmup_steps < first_cycle_steps
        
        self.first_cycle_steps = first_cycle_steps # first cycle step size
        self.cycle_mult = cycle_mult # cycle steps magnification
        self.base_max_lr = max_lr # first max learning rate
        self.max_lr = max_lr # max learning rate in the current cycle
        self.min_lr = min_lr # min learning rate
        self.warmup_steps = warmup_steps # warmup step size
        self.gamma = gamma # decrease rate of max learning rate by cycle
        
        self.cur_cycle_steps = first_cycle_steps # first cycle step size
        self.cycle = 0 # cycle count
        self.step_in_cycle = last_epoch # step size of the current cycle

        self.lr_scales = [param_group.get("lr_scale", 1.0) for param_group in optimizer.param_groups]
        
        # sanity-check that the user-supplied initial LRs are consistent
        # note that user-supplied initial LRs ("lr" key) are not actually used for training.
        init_lrs = [param_group["lr"] for param_group in optimizer.param_groups]
        base = init_lrs[0] / self.lr_scales[0]
        
        if not base == self.max_lr:
            print(f"WARNING: Initial lr {base} does not match max_lr {self.max_lr}. "
                  "Scheduler will outmatically scale lr to match max_lr instead of using the optimizer's lr")
        if not all(abs(lr / scale - base) < 1e-8 for lr, scale in zip(init_lrs, self.lr_scales)):
            raise ValueError(
                "Initial param-group LRs must equal base_lr * lr_scale for a single shared base_lr"
            )
        super(CosineAnnealingWarmupRestarts, self).__init__(optimizer, last_epoch)
        
        # set learning rate min_lr
        self._init_lr()
    
    def _init_lr(self):
        self.base_lrs = [self.min_lr * s for s in self.lr_scales]
        for param_group, lr in zip(self.optimizer.param_groups, self.base_lrs):
            param_group["lr"] = lr
    
    def _global_lr(self):
        # step -1 ⇒ just after construction
        if self.step_in_cycle == -1:
            return self.min_lr
        # warm-up phase
        if self.step_in_cycle < self.warmup_steps:
            progress = self.step_in_cycle / float(self.warmup_steps)
            return self.min_lr + (self.max_lr - self.min_lr) * progress
        # cosine decay within the current cycle
        cosine_progress = (self.step_in_cycle - self.warmup_steps) / float(
            self.cur_cycle_steps - self.warmup_steps
        )
        return self.min_lr + (self.max_lr - self.min_lr) * (1 + math.cos(math.pi * cosine_progress)) / 2.0
    
    def get_lr(self):
        global_lr = self._global_lr()
        return [global_lr * scale for scale in self.lr_scales]

    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
            self.step_in_cycle = self.step_in_cycle + 1
            if self.step_in_cycle >= self.cur_cycle_steps:
                self.cycle += 1
                self.step_in_cycle = self.step_in_cycle - self.cur_cycle_steps
                self.cur_cycle_steps = int((self.cur_cycle_steps - self.warmup_steps) * self.cycle_mult) + self.warmup_steps
        else:
            if epoch >= self.first_cycle_steps:
                if self.cycle_mult == 1.:
                    self.step_in_cycle = epoch % self.first_cycle_steps
                    self.cycle = epoch // self.first_cycle_steps
                else:
                    n = int(math.log((epoch / self.first_cycle_steps * (self.cycle_mult - 1) + 1), self.cycle_mult))
                    self.cycle = n
                    self.step_in_cycle = epoch - int(self.first_cycle_steps * (self.cycle_mult ** n - 1) / (self.cycle_mult - 1))
                    self.cur_cycle_steps = self.first_cycle_steps * self.cycle_mult ** (n)
            else:
                self.cur_cycle_steps = self.first_cycle_steps
                self.step_in_cycle = epoch
                
        self.max_lr = self.base_max_lr * (self.gamma**self.cycle)
        self.last_epoch = math.floor(epoch)
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group['lr'] = lr