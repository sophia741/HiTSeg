全部代码将在录用后公开

 项目结构

nnunet/
├── network_architecture/
│   ├── generic_UNet.py            
│   ├── sat_attach.py             
│   └── *.csv                      
├── pretrained/
│                 
└── training/network_training/
    ├── nnUNetTrainerV2.py         
    ├── train_t2s_tvc_524.py       
    ├── train_t2s_tvc_555.py       
    ├── predict_*.py              
    ├── run_eval_*.py             
    └── unwindow_gc.py          
