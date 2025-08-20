import argparse

import torch
torch.set_float32_matmul_precision('high')
import pytorch_lightning as pl

import os
import sys
from ecg_lit import ECGDataModule
from finetune_callback import FineTuneCallback, FineTuneLogCallback, FineTuneTQDMCallback
from infomin_callback import InfoMinCallback
from omegaconf import OmegaConf, MISSING
from datetime import datetime
import shutil

def get_args_parser():
    parser = argparse.ArgumentParser('ssl module', add_help=False)
    parser.add_argument('--cfg_file', required=True)
    return parser

def main(args):
    cfg = OmegaConf.load(args.cfg_file)
    seed = cfg.SEED
    pl.seed_everything(seed, workers=True)
    
    if cfg.PRETRAIN.METHOD == "MOCO":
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
    else:
        raise NotImplementedError(f"Training mode {args.training_mode} is not implemented.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_root = os.path.join(cfg.OUTPUT_DIR, f"{cfg.STUDY_NAME}_{timestamp}")
    
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:    
        os.makedirs(save_root, exist_ok=True)
        shutil.copyfile(args.cfg_file, os.path.join(save_root, "config.yaml"))    
    
    save_ckpt = pl.callbacks.ModelCheckpoint(
        dirpath=save_root,
        filename="ssl_{epoch:03d}-{val_loss:.4f}",
        every_n_epochs=10,
        save_top_k=-1,
        save_last=False,
    )
    logger = pl.loggers.CSVLogger(
            save_root,
            name="pretrain_log",
            version="",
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
        accelerator="gpu",
        num_sanity_val_steps=0,
        #devices=[0],
        devices=cfg.GPUS,
        strategy="ddp",
        precision=32,
        #strategy="ddp_find_unused_parameters_true",
        accumulate_grad_batches=cfg.PRETRAIN.ACCUM_ITER,
        max_epochs=cfg.PRETRAIN.EPOCHS,
        log_every_n_steps=10,
        callbacks=[
            save_ckpt,
            FineTuneTQDMCallback(), # have to call before finetune-callbacks
            *callbacks,
            FineTuneLogCallback(world_size=len(cfg.GPUS)) # have to call after finetune-callbacks
        ],
        logger = logger
    )
    trainer.fit(ssl_lit, ssl_dm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser('MAE pre-training', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
