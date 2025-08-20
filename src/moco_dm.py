import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split
from dataset import ECGDataset
import pandas as pd
import copy
import pickle as pkl
from typing import Any, Literal
import numpy as np


def load_dict(filename_: str) -> Any:
    with open(filename_, 'rb') as f:
        ret_di = pkl.load(f)
    return ret_di


class MocoECGDataset(ECGDataset):
    def __init__(self, df, task, split, path_x, cfg, **kwargs):
        super(MocoECGDataset, self).__init__(df, task, split, path_x, cfg, **kwargs)

    def __getitem__(self, idx):
        label = self.labels[idx]
        sample_rate = int(self.sample_rates[idx])
        ecg = load_dict(self.filenames[idx])

        if isinstance(ecg, dict):
            ecg = np.stack([ecg[lead] for lead in self.lead])
        elif isinstance(ecg, np.ndarray):
            ecg = ecg[[self._LEAD_KEYS.index(lead) for lead in self.lead]]

        ecg1 = self.signal_processor(ecg,
                                    original_sample_rate=sample_rate,
                                    on_off_set=None)
        ecg2 = self.signal_processor(ecg,
                                    original_sample_rate=sample_rate,
                                    on_off_set=None)
        ecg = self.signal_processor(ecg,
                                    original_sample_rate=sample_rate,
                                    on_off_set=None)
        
        ecg1 = self.augment_fn(ecg1.squeeze())
        ecg2 = self.augment_fn(ecg2.squeeze())

        data = {'input': ecg.astype(np.float32).squeeze(),
                'input_aug1': ecg1.astype(np.float32).squeeze(),
                'input_aug2': ecg2.astype(np.float32).squeeze(),
                'label': label.astype(np.float32)}
        
        return data
    

class MocoECGDataModule(pl.LightningDataModule):
    def __init__(self, cfg, datasets= list[str], ):
        super().__init__()
        
        self.cfg = copy.deepcopy(cfg)
        self.batch_size = cfg.DATALOADER.BATCH_SIZE
        self.num_workers = cfg.DATALOADER.NUM_WORKERS

        self.train_dataset = None
        self.valid_dataset = None
        self.test_dataset = None
        
        for dataset_name, split in zip(datasets, ["train", "valid", "test"]):
            if dataset_name == "":
                continue
            _cfg = cfg
            _cfg.DATASET = getattr(cfg.DATASETS, dataset_name)
            
            df = pd.read_pickle(_cfg.DATASET.INDEX_PATH)
            if len(_cfg.DATASET.SPLIT) > 0:
                df = df[df['STRAT_FOLD'].isin(_cfg.DATASET.SPLIT)]

            dataset = MocoECGDataset(
                df, task=_cfg.DATASET.TASKS, split=split, path_x=_cfg.DATASET.WAVEFORM_DIR, cfg=_cfg
            )
            setattr(self, f"{split}_dataset", dataset)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.valid_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
