import os
import pickle as pkl
from typing import Any, Literal

import numpy as np
from torch.utils.data import Dataset

from augmentation import ECGRandAugment
from preprocessing import ECGProcessing


def load_dict(filename_: str) -> Any:
    with open(filename_, 'rb') as f:
        ret_di = pkl.load(f)
    return ret_di

class ECGDataset(Dataset):
    _LEAD_KEYS = ['I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    def __init__(self,
                 df,
                 task,
                 split: Literal['train', 'valid', 'test'],
                 path_x,
                 cfg,
                 **kwargs):
        """
        Args:
            df: pd.DataFrame / index df
            cfg: CfgNode
            mode: str / (train, valid, test)
            path_x: str / directory path for waveform
        """
        filenames = df[cfg.DATASET.FILENAME_COLUMN].tolist()
        self.df = df
        self.filenames = [os.path.join(path_x, f) for f in filenames]
        self.lead = ['I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
        assert all([lead in self._LEAD_KEYS for lead in self.lead]), \
            f"Invalid lead names: {[lead not in self._LEAD_KEYS for lead in self.lead]}"
        self.task = task  # which tasks to use
        self.mode = split
        self.cfg = cfg
        
        if cfg.DATASET.TASKS.__len__() > 0:
            if not all([x in self.df.columns for x in self.task]):
                not_included_cols = [x for x in self.task if x not in self.df.columns]
                raise KeyError(f"{not_included_cols} are not included in df columns")
            self.labels = self.df[self.task].values
        else:
            self.labels = np.zeros((len(self.df), 1), dtype=np.float32)
        
        self.sample_rates = self.df['SAMPLE_RATE'].values if 'SAMPLE_RATE' in self.df.columns else [500] * len(self.df)

        self.signal_processor = ECGProcessing.init_from_params(split, cfg)

        self.use_rand_augment = cfg.DATA_AUGMENTATION.RAND_AUGMENT.IS_ENABLED
        if self.use_rand_augment:
            self.augment_fn = ECGRandAugment(
                sig_len_sec=cfg.PREPROCESSING.SIGNAL_LEN_CUT_SEC,
                sample_rate=cfg.PREPROCESSING.SAMPLE_RATE,
                op_names=cfg.DATA_AUGMENTATION.RAND_AUGMENT.OP_NAMES,
                level=cfg.DATA_AUGMENTATION.RAND_AUGMENT.LEVEL,
                num_layers=cfg.DATA_AUGMENTATION.RAND_AUGMENT.NUM_LAYERS
            )
        
        self.texts = df['DIAGNOSIS'].tolist() if 'DIAGNOSIS' in df.columns else None

    def __len__(self) -> int:
        return len(self.filenames)


    def __getitem__(self, idx) -> dict:  # get one data point
        label = self.labels[idx]
        sample_rate = int(self.sample_rates[idx])
        ecg = load_dict(self.filenames[idx])

        # read values of predefined leads
        if isinstance(ecg, dict):
            ecg = np.stack([ecg[lead] for lead in self.lead])
        elif isinstance(ecg, np.ndarray):
            ecg = ecg[[self._LEAD_KEYS.index(lead) for lead in self.lead]]

        # (Feature masking) -> Random cropping -> (Resampling) -> (Filtering) -> Standardization
        ecg = self.signal_processor(ecg,
                                    original_sample_rate=sample_rate,
                                    on_off_set=None)
        if self.use_rand_augment and self.mode == 'train':
            ecg = self.augment_fn(ecg)

        data = {
            'input': ecg.astype(np.float32).squeeze(), 
            'label': label.astype(np.float32)   
        }
        if self.texts is not None:
            data['text'] = self.texts[idx]

        if self.mode != 'train':
            data['fname'] = self.filenames[idx]
        return data

    def __repr__(self) -> str:
        return f"ECGDataset(labels={self.task}, len={len(self)})"
