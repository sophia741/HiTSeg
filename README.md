         #  HiTSeg: Hierarchical Clinical Knowledge-Guided Multimodal Fusion for 3D Gastrointestinal Tumor Segmentation


Full README and code will coming soon!


## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Training](#training)
- [Contact](#contact)


## Overview

We propose HiTseg，a hierarchical report-guided fusion framework that adapts lesion-related clinical report tokens to different visual scales and integrates scale-aware semantic guidance into the decoding hierarchy. 

## Project Structure

```
HiTSeg/
├── network_architecture/
│   ├── generic_UNet.py            
│   ├── sat_attach.py              
│   └── *.csv                      
└── training/network_training/
    ├── nnUNetTrainerV2.py         
    ├── train_t2s_tvc_524.py      
    ├── train_t2s_tvc_555.py       
    ├── predict_*.py               
    ├── run_eval_*.py           
    └── unwindow_gc.py             
```


## Installation

### Requirements

| Package | Version |
| --- | --- |
| Python | 3.9.23 |
| PyTorch | 2.8.0 (CUDA 12.8) |
| numpy | 2.0.2 |
| transformers | 4.57.0 |
| batchgenerators | 0.25.1 |
| pandas | 2.3.3 |
| nibabel | 5.3.2 |
| scipy | 1.13.1 |
| scikit-image | 0.24.0 |
| SimpleITK | 2.5.2 |

### Install from source

```bash
git clone "<本仓库地址>" HiTSeg
cd HiTSeg
pip install -e .
pip install transformers
```

Note that `transformers` is not included in `setup.py`
and must be installed separately.

### Pretrained Weights

- CLIP text encoder: `openai/clip-vit-base-patch32`

## Training

### Colorectal Cancer Segmentation

```bash
cd /nas/Documents/HiTSeg

python training/network_training/train_t2s_tvc_524.py
```




## Contact
If you encounter any problems, Please feel free contact me <a href="1229893867@qq.com" title="Email">1229893867@qq.com</a><br>





 
