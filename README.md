# ECG-MoCo: Self-Supervised Learning for ECG Signal Analysis

[![Python](https://img.shields.io/badge/Python-3.11.11-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-red.svg)](https://pytorch.org/)
[![PyTorch Lightning](https://img.shields.io/badge/PyTorch%20Lightning-2.5.0-yellow.svg)](https://lightning.ai/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

The official implementation of the paper **"Revisiting Momentum Contrast for ECG Self-Supervised Learning"**.

## 📋 Table of Contents

- [Quick Start](#🚀-quick-start)
- [Installation](#📦-installation)
- [Data Preparation](#📊-data-preparation)
- [Usage](#🎮-usage)
- [Configuration](#⚙️-configuration)


## 🚀 Quick Start

We **strongly recommend** using a **multi-GPU machine with at least 192GB of total VRAM**, as our training setup uses a large batch size of **1536**.

---

### Step 1: Set Up the Repository

You can either **extract the compressed code archive** or **clone the Git repository** (available after the revision process):

```bash
cd ecg-moco
unzip ecg-moco-code.zip
```


### Step 2. Install Dependencies
You can set up the environment using either **Docker** or **Conda**:

<details> <summary><strong>🐳 Option A: Using Docker</strong></summary>

We provide a `Dockerfile` and a helper script. Simply run:

```bash
bash build.sh
```

</details> <details> <summary><strong>🧪 Option B: Using Conda</strong></summary>
First, create and activate a new conda environment:

```bash
conda create -n ecg-moco python=3.11
conda activate ecg-moco
```

Then install the required Python packages:

```bash
pip install -r requirements.txt
```

</details>


### Step 3. Download Dataset
Please refer [Data Preparation](#📊-data-preparation) Section

### Step 4. Start Training
```bash
python src/main.py --cfg_file configs/moco.yaml
```

## 📦 Installation

### Prerequisites

- **Python**: 3.11
- **PyTorch**: 2.6.0
- **CUDA**: 12.6
- **RAM**: 192GB+ recommended
- **Storage**: 50GB+ for datasets

### Detailed Setup

You can set up the environment using either **Docker** or **Conda**:

<details> <summary><strong>🐳 Option A: Using Docker</strong></summary>

We provide a `Dockerfile` and a helper script. Simply run:

```bash
bash build.sh
```

</details> <details> <summary><strong>🧪 Option B: Using Conda</strong></summary>
First, create and activate a new conda environment:

```bash
conda create -n ecg-moco python=3.9
conda activate ecg-moco
```

Then install the required Python packages:

```bash
pip install -r requirements.txt
```

</details>

## 📊 Data Preparation

### Supported Datasets

| Dataset | Size | Access | Description |
|---------|------|--------|-------------|
| **MIMIC-IV-ECG** | ~50GB | Credentialed | Large-scale ICU ECG data |
| **PTB-XL** | ~5GB | Public | Annotated 12-lead ECG dataset |
| **CPSC2018** | ~2GB | Public | Arrhythmia detection challenge |
| **CSN** | ~1GB | Public | Multi-hospital ECG collection |

---

### Dataset Download Instructions

We provide links to publicly available ECG datasets used in our experiments. Please download the raw ECG signal files from the following sources:

- **MIMIC-IV-ECG**  
  [https://physionet.org/content/mimic-iv-ecg/1.0/](https://physionet.org/content/mimic-iv-ecg/1.0/)
  ⚠️ Access requires completion of the [CITI "Data or Specimens Only Research" course](https://about.citiprogram.org/) and credentialed PhysioNet account.

- **PTB-XL**  
  [https://physionet.org/content/ptb-xl/1.0.3/](https://physionet.org/content/ptb-xl/1.0.3/)

- **CPSC 2018**  
  [https://physionet.org/content/challenge-2020/1.0.2/](https://physionet.org/content/challenge-2020/1.0.2/)

- **Chapman-Shaoxing-Ningbo (CSN)**  
  [https://physionet.org/content/ecg-arrhythmia/1.0.0/](https://physionet.org/content/ecg-arrhythmia/1.0.0/)


### Data Preprocessing

Each ECG signal must be saved as a `.pkl` file with the following dictionary format:

```python
{'I': array([-0.02 , -0.03 , -0.035, ..., -0.02 , -0.035, -0.04 ]),
 'II': array([-0.39 , -0.4  , -0.405, ..., -0.06 , -0.065, -0.07 ]),
 'III': array([-0.37, -0.37, -0.37, ..., -0.04, -0.03, -0.03]),
 'AVR': array([0.205, 0.215, 0.22 , ..., 0.04 , 0.05 , 0.055]),
 'AVF': array([-0.38 , -0.385, -0.385, ..., -0.05 , -0.045, -0.05 ]),
 'AVL': array([ 0.17 ,  0.165,  0.165, ...,  0.005, -0.005, -0.01 ]),
 'V1': array([0.14 , 0.14 , 0.14 , ..., 0.04 , 0.04 , 0.045]),
 'V2': array([0.185, 0.18 , 0.165, ..., 0.055, 0.045, 0.045]),
 'V3': array([ 0.13 ,  0.14 ,  0.13 , ..., -0.06 , -0.065, -0.07 ]),
 'V4': array([ 0.09 ,  0.08 ,  0.065, ..., -0.06 , -0.065, -0.07 ]),
 'V5': array([ 0.17 ,  0.16 ,  0.14 , ..., -0.005, -0.01 , -0.01 ]),
 'V6': array([ 0.155,  0.14 ,  0.135, ..., -0.065, -0.065, -0.065])}
```

⚠️ **Important Note**

Please ensure that all signals are **converted to millivolt (mV) scale**, not microvolt (µV) scale, before processing.



### Data Organization

Please download index of dataset from [here](https://drive.google.com/drive/folders/12mEmYFYOhIqo_SVuNDIrw6TE-m8jHMqg?usp=sharing), and place files as follows:

```
data/
├── index/                             # Pickled index files per dataset
│   ├── mimic4_merl_filtered.pkl       # MIMIC-IV-ECG index (filtered)
│   ├── PTB_XL_SUPER_CLASS.pkl         # PTB-XL index (superclass labels)
│   ├── PTB_XL_SUB_CLASS.pkl           # PTB-XL index (subclass labels)
│   ├── PTB_XL_FORM.pkl                # PTB-XL index (form-based labels)
│   ├── PTB_XL_RHYTHM.pkl              # PTB-XL index (rhythm-based labels)
│   ├── CPSC2018.pkl                   # CPSC2018 index
│   └── CSN.pkl                        # CSN index
│
├── mimic4/                            # MIMIC-IV-ECG waveform data
│   └── *.pkl                          # Individual waveform pickle files
│
├── ptb-xl/                            # PTB-XL waveform data
│   └── *.pkl
│
├── cpsc2018/                          # CPSC2018 waveform data
│   └── *.pkl
│
└── csn/                               # Chapman-Shaoxing-Ningbo waveform data
    └── *.pkl

```

## 🎮 Usage
Running `main.py` or `eval.py` will automatically utilize multiple GPUs using **Distributed Data Parallel (DDP)**.  
You can specify which GPUs to use via the configuration file.

### Training

```bash
python src/main.py --cfg_file configs/moco.yaml
```

### Evaluation

```bash
python src/eval.py --ckpt_path {path}
```


## ⚙️ Configuration

The project uses YAML configuration files for easy customization. Key configuration sections:

### Training Configuration

Below is a sample configuration for pretraining using MoCo:

```yaml
PRETRAIN:
  METHOD: MOCO
  EPOCHS: 100
  ACCUM_ITER: 1                # Grad Accumulation
  DATASETS: ["MIMIC_MERL_FILT", "PTB_XL", ""] # [Train, Valid, Test] Dataset
  MOCO:
    LR: 1e-4                   # Learning rate
    WEIGHT_DECAY: 0.01         # Weight decay
    MOMENTUM: 0.99             # Momentum for momentum encoder
    TEMPERATURE: 0.2           # Temperature for contrastive loss

```

### Linear Probing & InfoMin Analysis (Callbacks)

We implement both **linear probing evaluations** and **InfoMin analysis** using `pl.Callback` from PyTorch Lightning.  
Each evaluation or analysis task is registered as a callback and can be selectively activated through the config file.

- Callbacks are executed **in the order specified**.
- You can control which callbacks to run by modifying the config.
- Estimated runtime for each callback is provided for reference.

Example configuration snippet:

```yaml
EVALUATION:
  EVALUATIONS:
    - "LP_CPSC2018"                    
    - "LP_CPSC2018_TEN_PCT"            
    - "LP_CPSC2018_ONE_PCT"            
    - "LP_CSN"                         
    - "LP_CSN_TEN_PCT"                 
    - "LP_CSN_ONE_PCT"                 
    - "LP_PTB_XL_SUPER_CLASS"          
    - "LP_PTB_XL_SUPER_CLASS_TEN_PCT"  
    - "LP_PTB_XL_SUPER_CLASS_ONE_PCT"  
    - "LP_PTB_XL_SUB_CLASS"            
    - "LP_PTB_XL_SUB_CLASS_TEN_PCT"    
    - "LP_PTB_XL_SUB_CLASS_ONE_PCT"    
    - "LP_PTB_XL_FORM"                 
    - "LP_PTB_XL_FORM_TEN_PCT"         
    - "LP_PTB_XL_FORM_ONE_PCT"         
    - "LP_PTB_XL_RHYTHM"               
    - "LP_PTB_XL_RHYTHM_TEN_PCT"       
    - "LP_PTB_XL_RHYTHM_ONE_PCT"       
    - "INFO_MIN"
```

### Callbacks Detail Configuration

Below is an example of how to configure each callback in detail.  
You can set training hyperparameters independently for each linear probing task.

- `DATASETS`: Specifies the training/validation/test splits.
- `NAME`: Logging identifier for the experiment.
- `EPOCHS`: Number of epochs for linear probing.
- `INTERVAL`: Run the callback every `INTERVAL` epochs during pretraining.
- `LINEAR_EVAL`: Whether to perform linear evaluation.
- `LR`: Learning rate for the linear classifier.
- `WARMUP_EPOCHS`: Number of warm-up epochs.
- `TARGET_RANK`: GPU rank that runs this evaluation (for multi-GPU setups).

Example configuration:

```yaml
#### LINEAR PROBING DATASETS ###############################################

LP_CPSC2018:
  DATASETS: ["CPSC2018_TRAIN", "CPSC2018_VALID", "CPSC2018_TEST"] 
  NAME: "linear_probe_cpsc2018"       # Logging name
  EPOCHS: 50                          # Number of epochs
  INTERVAL: 10                        # Callback interval (every 10 epochs)
  LINEAR_EVAL: True                   # Enable linear evaluation
  LR: 0.001                           # Learning rate
  WARMUP_EPOCHS: 5                    # Warm-up epochs
  TARGET_RANK: 6                      # GPU rank for callback execution
```

### Dataset Config

Each dataset used in training or evaluation must be specified with its corresponding file index and waveform directory.

Key fields include:

- `INDEX_PATH`: Path to the dataset index `.pkl` file.
- `TASKS`: List of classification tasks or labels to be used.
- `WAVEFORM_DIR`: Directory containing the waveform `.pkl` files.
- `FILENAME_COLUMN`: Column name in the index file that points to waveform filenames.
- `SPLIT_COLUMN`: Column used to distinguish train/val/test splits.
- `SPLIT`: List of splits to include (e.g., `["train"]`, `["valid"]`, `["test"]`).

Example configuration:

```yaml
CPSC2018_TRAIN:
  INDEX_PATH: "./data/index/CPSC2018.pkl"
  TASKS: ['AFIB', 'VPC', 'NORM', '1AVB', 'CRBBB', 'STE', 'PAC', 'CLBBB', 'STD']
  WAVEFORM_DIR: "./data/cpsc2018"
  FILENAME_COLUMN: "FILE_NAME"
  SPLIT_COLUMN: "SPLIT_MERL"
  SPLIT: ["train"]
```
