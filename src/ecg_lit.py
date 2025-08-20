import pytorch_lightning as pl
from torch.utils.data import DataLoader, random_split
from dataset import ECGDataset
import pandas as pd
import copy

class ECGDataModule(pl.LightningDataModule):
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
                df = df[df[_cfg.DATASET.SPLIT_COLUMN].isin(_cfg.DATASET.SPLIT)]
                
            dataset = ECGDataset(
                df, task = _cfg.DATASET.TASKS, split = split, path_x = _cfg.DATASET.WAVEFORM_DIR, cfg = _cfg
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
