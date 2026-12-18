import os

# --- 代理设置（等效于：export https_proxy=... http_proxy=... all_proxy=...）---
#os.environ["https_proxy"] = "http://127.0.0.1:7897"
#os.environ["http_proxy"]  = "http://127.0.0.1:7897"
#os.environ["all_proxy"]   = "socks5://127.0.0.1:7897"

# 同步设置大写（有些库只认大写）
#os.environ["HTTPS_PROXY"] = os.environ["https_proxy"]
#os.environ["HTTP_PROXY"]  = os.environ["http_proxy"]
#os.environ["ALL_PROXY"]   = os.environ["all_proxy"]

# ========= 1) 必填：三大路径（按你机器实际路径替换！） =========
# 建议将这三行写进 ~/.bashrc，之后就不用每次设
os.environ.setdefault("nnUNet_raw_data_base", "/nas/chenyang/Documents/nnUNet/nnUNetFrame/DATASET/nnUNet_raw/")
os.environ.setdefault("nnUNet_preprocessed",  "/nas/chenyang/Documents/nnUNet/nnUNetFrame/DATASET/nnUNet_preprocessed/")
os.environ.setdefault("RESULTS_FOLDER",       "/nas/chenyang/Documents/nnUNet/nnUNetFrame/DATASET/nnUNet_trained_models/")


# ==== 必填：提示 CSV（两列：id,text），示例行：
# 10970240,The lesion site is sigmoid colon, located at left colon, with T stage 3, N stage N2.
os.environ["NNUNET_TEXT_FREEZE"] = "1"   # 固定 clip-bert，不微调文本塔
os.environ["NNUNET_TEXT_MAXLEN"] = "77"

os.environ["NNUNET_HINT_CSV"] = "/nas/chenyang/Documents/nnUNet/nnunet/network_architecture/translated.csv"
# === 文本编码器设置 ===
# 1) base CLIP 模型架构（和 tokenizer 一致即可）
os.environ["NNUNET_TEXT_MODEL"] = "openai/clip-vit-base-patch32"
# 如果你想用 ViT-B/32 或别的 clip 版本，就把这里换成对应名字
# 2) clip-bert 预训练权重（作者给的 params.pth）
os.environ["NNUNET_TEXT_WEIGHTS"] = "/nas/chenyang/Documents/nnUNet/nnunet/pretrained/params.pth"
# 3) 是否只用本地缓存（你之前是在线加载，可以先设 0）
os.environ["NNUNET_HF_LOCAL_ONLY"] = "0"
# 如果你之后把 base 模型也下载到本地缓存，可以设成 1

# 4) 需要的话可以显式指定 cache 目录（可选）
# os.environ["NNUNET_HF_CACHE"] = "/your/hf_cache"

# ==== 开关（可按需调整做消融）====
os.environ["NNUNET_T2S_ENABLE"] = "1"      # 0 关掉 Token-to-Scale
os.environ["NNUNET_T2S_RULE"] = "0.8"      # 文本规则先验占比 0~1
os.environ["NNUNET_T2S_LOW"]  = "0"        # 低/中/高 注入的解码层索引（可不设，用默认）
os.environ["NNUNET_T2S_MID"]  = "3"
os.environ["NNUNET_T2S_HIGH"] = "5"

os.environ["NNUNET_TVC_ENABLE"] = "1"      # 0 关掉 Dense T–V Contrast
os.environ["NNUNET_TVC_LAMBDA"] = "0.07"
os.environ["NNUNET_TVC_TAU"] = "0.05"
os.environ["NNUNET_TVC_POSK"] = "64"
os.environ["NNUNET_TVC_NEGK"] = "3072"
os.environ["NNUNET_TVC_DROP_HARDK"] = "128"
os.environ["NNUNET_TVC_TOPTOK"] = "6"

# SAT 辅助 BCE 权重 & 前景定义
os.environ["NNUNET_SAT_LAMBDA"] = "0.05"
os.environ["NNUNET_SAT_FG_ANY"] = "1"      # 1=把所有非0类并为前景

from nnunet.training.network_training.nnUNetTrainerV2 import nnUNetTrainerV2

trainer = nnUNetTrainerV2(
    plans_file="/nas/chenyang/Documents/nnUNet/nnUNetFrame/DATASET/nnUNet_preprocessed/Task524_CRC/nnUNetPlansv2.1_plans_3D.pkl",
    fold=1,
    output_folder="/nas/chenyang/Documents/nnUNet/nnUNetFrame/DATASET/nnUNet_trained_models/nnUNet/3d_fullres/Task524_CRC",
    dataset_directory="/nas/chenyang/Documents/nnUNet/nnUNetFrame/DATASET/nnUNet_preprocessed/Task524_CRC",
    deterministic=True, fp16=True,stage=1
)

trainer.initialize(training=True)

# —— 跑训练 ——
try:
    trainer.run_training()
finally:
    # （如果你之前加过 _finish() 的“善后”，这里保留；没有也没关系）
    for name in ('tr_gen','val_gen'):
        gen = getattr(trainer, name, None)
        if gen is not None and hasattr(gen, '_finish'):
            try: gen._finish()
            except: pass

# —— 训练结束：加载最佳权重并做“离线验证/预测验证集” ——
# 训练结束：加载最优权重
# 加载最佳/最新权重
if hasattr(trainer, "load_best_checkpoint"):
    trainer.load_best_checkpoint(train=False)
else:
    trainer.load_latest_checkpoint(train=False)

# ★ 用带文本的离线验证（会把每例文本灌进 forward）
# ======= 离线验证（已有） =======
out_raw = trainer.validate_with_texts(
    save_softmax=False,
    validation_folder_name="validation_raw",
    overwrite=True,
)

# ======= 选择并应用后处理（新增） =======
# —— 1) 先生成 summary.json（determine_postprocessing 需要这个）——
from glob import glob
from batchgenerators.utilities.file_and_folder_operations import join, subfiles
from nnunet.evaluation.evaluator import aggregate_scores

pred_dir = join(trainer.output_folder, "validation_raw")
gt_dir   = getattr(trainer, "gt_niftis_folder", None)

# 与预测同名的 GT（确保文件名一致，如 1234.nii.gz）
pairs = [[join(pred_dir, f), join(gt_dir, f)] for f in subfiles(pred_dir, suffix=".nii.gz", join=False)]
labels = list(range(1, trainer.num_classes))   # 背景=0；前景类为 1..K

aggregate_scores(
    pairs, labels=labels,
    json_output_file=join(pred_dir, "summary.json"),
    json_author="user", num_threads=8
)

# —— 2) 选择并应用后处理（你的分支：postprocessing.connected_components）——
from nnunet.postprocessing.connected_components import determine_postprocessing  # ★注意路径
# 该函数会：读取 validation_raw/summary.json → 搜索最优策略 → 将结果写入 final_subf_name 指定的目录
determine_postprocessing(
    base=trainer.output_folder,            # 传 fold_4 这个目录
    gt_labels_folder=gt_dir,               # GT NIfTI 目录
    raw_subfolder_name="validation_raw",   # 你的离线预测输出
    temp_folder="pp_temp",
    final_subf_name="validation_raw_postprocessed",
    processes=8,                           # CPU 线程，按机子改
    dice_threshold=0,                      # 只有更好才应用
    debug=False,
    advanced_postprocessing=False,         # 先用常规 KLC/小连通域策略
    pp_filename="postprocessing.json"
)
print("[PP] done. See:", join(trainer.output_folder, "validation_raw_postprocessed"))




trainer.print_to_log_file("OFFLINE validation with texts finished.")
