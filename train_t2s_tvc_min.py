import os


#os.environ["HTTPS_PROXY"] = os.environ["https_proxy"]
#os.environ["HTTP_PROXY"]  = os.environ["http_proxy"]
#os.environ["ALL_PROXY"]   = os.environ["all_proxy"]


os.environ.setdefault("nnUNet_raw_data_base", "/nas/Documents/nnUNet/nnUNetFrame/DATASET/nnUNet_raw/")
os.environ.setdefault("nnUNet_preprocessed",  "/nas/Documents/nnUNet/nnUNetFrame/DATASET/nnUNet_preprocessed/")
os.environ.setdefault("RESULTS_FOLDER",       "/nas/Documents/nnUNet/nnUNetFrame/DATASET/nnUNet_trained_models/")



os.environ["NNUNET_TEXT_FREEZE"] = "1"   
os.environ["NNUNET_TEXT_MAXLEN"] = "77"
os.environ["NNUNET_HINT_CSV"] = "/nas/Documents/nnUNet/nnunet/network_architecture/translated.csv"
os.environ["NNUNET_TEXT_MODEL"] = "openai/clip-vit-base-patch32"
os.environ["NNUNET_TEXT_WEIGHTS"] = "/nas/Documents/nnUNet/nnunet/pretrained/params.pth"
os.environ["NNUNET_HF_LOCAL_ONLY"] = "0"





# ==== 开关（可按需调整做消融）====
os.environ["NNUNET_T2S_ENABLE"] = "1"      
os.environ["NNUNET_T2S_RULE"] = "0.8"      
os.environ["NNUNET_T2S_LOW"]  = "0"       
os.environ["NNUNET_T2S_MID"]  = "3"
os.environ["NNUNET_T2S_HIGH"] = "5"

os.environ["NNUNET_TVC_ENABLE"] = "1"     
os.environ["NNUNET_TVC_LAMBDA"] = "0.07"
os.environ["NNUNET_TVC_TAU"] = "0.05"
os.environ["NNUNET_TVC_POSK"] = "64"
os.environ["NNUNET_TVC_NEGK"] = "3072"
os.environ["NNUNET_TVC_DROP_HARDK"] = "128"
os.environ["NNUNET_TVC_TOPTOK"] = "6"


os.environ["NNUNET_SAT_LAMBDA"] = "0.05"
os.environ["NNUNET_SAT_FG_ANY"] = "1"     

from nnunet.training.network_training.nnUNetTrainerV2 import nnUNetTrainerV2

trainer = nnUNetTrainerV2(
    plans_file="/nas/chenyang/Documents/nnUNet/nnUNetFrame/DATASET/nnUNet_preprocessed/Task524_CRC/nnUNetPlansv2.1_plans_3D.pkl",
    fold=1,
    output_folder="/nas/chenyang/Documents/nnUNet/nnUNetFrame/DATASET/nnUNet_trained_models/nnUNet/3d_fullres/Task524_CRC",
    dataset_directory="/nas/chenyang/Documents/nnUNet/nnUNetFrame/DATASET/nnUNet_preprocessed/Task524_CRC",
    deterministic=True, fp16=True,stage=1
)

trainer.initialize(training=True)


try:
    trainer.run_training()
finally:
    for name in ('tr_gen','val_gen'):
        gen = getattr(trainer, name, None)
        if gen is not None and hasattr(gen, '_finish'):
            try: gen._finish()
            except: pass


if hasattr(trainer, "load_best_checkpoint"):
    trainer.load_best_checkpoint(train=False)
else:
    trainer.load_latest_checkpoint(train=False)

out_raw = trainer.validate_with_texts(
    save_softmax=False,
    validation_folder_name="validation_raw",
    overwrite=True,
)
from glob import glob
from batchgenerators.utilities.file_and_folder_operations import join, subfiles
from nnunet.evaluation.evaluator import aggregate_scores

pred_dir = join(trainer.output_folder, "validation_raw")
gt_dir   = getattr(trainer, "gt_niftis_folder", None)


pairs = [[join(pred_dir, f), join(gt_dir, f)] for f in subfiles(pred_dir, suffix=".nii.gz", join=False)]
labels = list(range(1, trainer.num_classes))   

aggregate_scores(
    pairs, labels=labels,
    json_output_file=join(pred_dir, "summary.json"),
    json_author="user", num_threads=8
)

from nnunet.postprocessing.connected_components import determine_postprocessing  
determine_postprocessing(
    base=trainer.output_folder,           
    gt_labels_folder=gt_dir,               
    raw_subfolder_name="validation_raw",   
    temp_folder="pp_temp",
    final_subf_name="validation_raw_postprocessed",
    processes=8,                           
    dice_threshold=0,                      
    debug=False,
    advanced_postprocessing=False,         
    pp_filename="postprocessing.json"
)
print("[PP] done. See:", join(trainer.output_folder, "validation_raw_postprocessed"))




trainer.print_to_log_file("OFFLINE validation with texts finished.")
