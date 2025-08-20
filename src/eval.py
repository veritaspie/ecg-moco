import argparse

import torch
torch.set_float32_matmul_precision('high')
import pytorch_lightning as pl

import os
import sys
from mae_lit import MAELitModule
from ijepa_lit import IJEPA_LitModule
from ecg_lit import ECGDataModule
from finetune_callback import FineTuneCallback, FineTuneLogCallback, FineTuneTQDMCallback
from infomin_callback import InfoMinCallback
from omegaconf import OmegaConf, MISSING
from datetime import datetime


def get_args_parser():
    parser = argparse.ArgumentParser('ssl module', add_help=False)
    parser.add_argument('--ckpt_path', required=True)
    return parser

def main(args):
    ckpt_path = args.ckpt_path   
    print(f"ckpt_path: {ckpt_path}")
    
    study_name = ckpt_path.split("/")[-2]
    epoch = os.path.basename(ckpt_path).split("-val_loss")[0].split("epoch=")[1]
    
    model_name = f"{study_name}_epoch_{epoch}"
    print(model_name)
    
    cfg = OmegaConf.load("../configs/moco.yaml")
    
    
    ################ change config for final evaluation ################
    for k in cfg.EVALUATION.keys():
        if k.startswith("LP_"):
            cfg.EVALUATION[k].EPOCHS = 100
            cfg.EVALUATION[k].INTERVAL = 1
    
    cfg.EVALUATION.INFO_MIN.INTERVAL = 1
    
    cfg.PRETRAIN.EPOCHS = 1
    cfg.PRETRAIN.SCHEDULER.WARMUP_STEPS = 0
    ##############################################################
    
    seed = cfg.SEED
    pl.seed_everything(seed, workers=True)

    from moco_lit import Moco_LitModule
    from moco_dm import MocoECGDataModule
    ssl_dm  = MocoECGDataModule(cfg, datasets=cfg.PRETRAIN.DATASETS)
    encoder_cfg = cfg.MODEL.VIT.copy()
    enc_override = cfg.PRETRAIN.MOCO.ENCODER
    if enc_override is not None and enc_override is not MISSING:
        encoder_cfg = OmegaConf.merge(encoder_cfg, enc_override)
    moco_args = {
        **{k.lower():v for k, v in cfg.PRETRAIN.MOCO.items() if k not in ["ENCODER"]},
        "encoder_args": {k.lower():v for k, v in encoder_cfg.items()},
        "scheduler_args": {k.lower():v for k, v in cfg.PRETRAIN.SCHEDULER.items()},
    }
    ssl_lit = Moco_LitModule(**moco_args)
    state_dict = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    ssl_lit.load_state_dict(state_dict, strict=True)
    
    logger = pl.loggers.CSVLogger(
        "./logs",
        name=model_name,
    )
    
    callbacks = []
    for cb_name in cfg.EVALUATION.EVALUATIONS:
        if cb_name == "INFO_MIN":
            from moco_dm import MocoECGDataset
            from augmentation import ECGRandAugment
            import pandas as pd
            _cfg = cfg.copy()
            _cfg.DATASET = getattr(cfg.DATASETS, cfg.EVALUATION.INFO_MIN.DATASET)
            
            infomin_ds = MocoECGDataset(
                df=pd.read_pickle(_cfg.DATASET.INDEX_PATH),
                task=_cfg.DATASET.TASKS, split="train", path_x=_cfg.DATASET.WAVEFORM_DIR, cfg=_cfg
            )
            
            augment_fns= []
            for augment_fn_alias in cfg.EVALUATION.INFO_MIN.AUGMENT_FNS:
                augment_fn_args = getattr(cfg.AUGMENTATION_ALIAS, augment_fn_alias)
                augment_fn = ECGRandAugment(
                    sig_len_sec=cfg.PREPROCESSING.SIGNAL_LEN_CUT_SEC,
                    sample_rate=cfg.PREPROCESSING.SAMPLE_RATE,
                    **{k.lower():v for k, v in augment_fn_args.items()},
                )
                augment_fns.append(augment_fn)

            callback = InfoMinCallback(
                tasks=infomin_ds.task,
                dataset=infomin_ds,
                augment_fns=augment_fns,
                names = cfg.EVALUATION.INFO_MIN.AUGMENT_FNS,
                **{k.lower():v for k, v in cfg.EVALUATION.INFO_MIN.items()
                   if k not in ["DATASET", "AUGMENT_FNS"]},
            )
            callbacks.append(callback)
        else:
            cb_args = cfg.EVALUATION.get(cb_name)
            ## override DATALOADER KEY
            _cfg = cfg.copy()
            _cfg.DATALOADER = cfg.FT_DATALOADER
            _cfg.DATA_AUGMENTATION.RAND_AUGMENT.IS_ENABLED = False
            ft_dm = ECGDataModule(_cfg, datasets=cb_args.DATASETS,)
            callback = FineTuneCallback(
                ft_dm = ft_dm,
                tasks = ft_dm.valid_dataset.task,
                **{k.lower():v for k, v in cb_args.items() if k not in ["DATASETS",]},
            )
            callbacks.append(callback)

    trainer = pl.Trainer(
        inference_mode=False,
        accelerator="gpu",
        devices=cfg.GPUS,
        strategy="ddp",
        precision=32,
        accumulate_grad_batches=cfg.PRETRAIN.ACCUM_ITER,
        max_epochs=cfg.PRETRAIN.EPOCHS,
        num_sanity_val_steps=0,
        log_every_n_steps=10,
        callbacks=[
            FineTuneTQDMCallback(),
            *callbacks,
            FineTuneLogCallback(world_size=len(cfg.GPUS))
        ],
        logger = logger
    )
    trainer.validate(ssl_lit, ssl_dm, ckpt_path=ckpt_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser('MoCo eval', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)