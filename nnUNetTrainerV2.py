
from collections import OrderedDict
from typing import Tuple, List, Optional
import os
import re

import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd

from nnunet.training.data_augmentation.data_augmentation_moreDA import get_moreDA_augmentation
from nnunet.training.loss_functions.deep_supervision import MultipleOutputLoss2
from nnunet.utilities.to_torch import maybe_to_torch, to_cuda
from nnunet.network_architecture.generic_UNet import Generic_UNet
from nnunet.network_architecture.initialization import InitWeights_He
from nnunet.network_architecture.neural_network import SegmentationNetwork
from nnunet.training.data_augmentation.default_data_augmentation import (
    default_2D_augmentation_params, get_patch_size, default_3D_augmentation_params
)
from nnunet.training.dataloading.dataset_loading import unpack_dataset
from nnunet.training.network_training.nnUNetTrainer import nnUNetTrainer
from nnunet.utilities.nd_softmax import softmax_helper
from sklearn.model_selection import KFold
from torch import nn
from torch.cuda.amp import autocast
from nnunet.training.learning_rate.poly_lr import poly_lr
from batchgenerators.utilities.file_and_folder_operations import *

import os, os.path as osp, re, inspect, numpy as np, pickle, types, torch
from batchgenerators.utilities.file_and_folder_operations import maybe_mkdir_p, join, isfile
from nnunet.inference.segmentation_export import save_segmentation_nifti_from_softmax

class nnUNetTrainerV2(nnUNetTrainer):
    def __init__(
        self, plans_file, fold, output_folder=None, dataset_directory=None,
        batch_dice=True, stage=None, unpack_data=True, deterministic=True, fp16=False
    ):
        super().__init__(plans_file, fold, output_folder, dataset_directory, batch_dice, stage, unpack_data,
                         deterministic, fp16)


        self.max_num_epochs = int(os.getenv("NNUNET_MAX_EPOCHS", "300"))  
        self.initial_lr = 1e-2
        self.deep_supervision_scales = None
        self.ds_loss_weights = None
        self.pin_memory = True


        self.text_csv_path = os.getenv(
            "NNUNET_HINT_CSV",
            os.path.join(os.path.dirname(__file__), "..", "..", "network_architecture", "hint_3_region.csv")
        )
        self.text_default = os.getenv("NNUNET_TEXT_DEFAULT", "condition")
        self.text_id_col = os.getenv("NNUNET_TEXT_ID_COL", "id")
        self.text_col = os.getenv("NNUNET_TEXT_COL", "text")
        self.lambda_sat = float(os.getenv("NNUNET_SAT_LAMBDA", "0.1"))
        self.sat_foreground_any = bool(int(os.getenv("NNUNET_SAT_FG_ANY", "1")))


        self.t2s_enable = bool(int(os.getenv("NNUNET_T2S_ENABLE", "1")))
        self.tvc_enable = bool(int(os.getenv("NNUNET_TVC_ENABLE", "1")))
        self.lambda_tvc = float(os.getenv("NNUNET_TVC_LAMBDA", "0.05"))
        self.tvc_tau = float(os.getenv("NNUNET_TVC_TAU", "0.07"))
        self.tvc_pos_k = int(os.getenv("NNUNET_TVC_POSK", "64"))
        self.tvc_neg_k = int(os.getenv("NNUNET_TVC_NEGK", "1536"))
        self.tvc_drop_hardk = int(os.getenv("NNUNET_TVC_DROP_HARDK", "64"))
        self.tvc_top_tokens = int(os.getenv("NNUNET_TVC_TOPTOK", "4"))

  
        self.text_drop_prob = float(os.getenv("NNUNET_TEXT_DROP_PROB", "0.0"))
        self.sat_pos_weight_max = float(os.getenv("NNUNET_SAT_POS_WEIGHT_MAX", "1.0"))
        self.tvc_dynamic_hardk = bool(int(os.getenv("NNUNET_TVC_DYNAMIC_HARDK", "0")))
        self.tvc_multiscale = bool(int(os.getenv("NNUNET_TVC_MULTISCALE", "0")))
        self.gran_mode = os.getenv("NNUNET_GRAN_MODE", "off").strip().lower()
        self.gran_small_max_cm = float(os.getenv("NNUNET_GRAN_SMALL_MAX_CM", "2.0"))  
        self.gran_large_min_cm = float(os.getenv("NNUNET_GRAN_LARGE_MIN_CM", "4.0"))  
        self.gran_off_weight = float(os.getenv("NNUNET_GRAN_OFF_WEIGHT", "0.0"))
        self.gran_source = os.getenv("NNUNET_GRAN_SOURCE", "mask").strip().lower()
        self.gran_mask_vox = float(os.getenv("NNUNET_GRAN_MASK_VOX", "0"))
        self._gran_logged = False
        self.lambda_size   = float(os.getenv("NNUNET_SIZE_LAMBDA", "0"))       
        self.size_tumor_cls = int(os.getenv("NNUNET_SIZE_TUMOR_CLASS", "2"))   
        self.size_calib    = float(os.getenv("NNUNET_SIZE_CALIB", "1.0"))     
        self.size_huber    = float(os.getenv("NNUNET_SIZE_HUBER", "1.0"))     
        self._size_re = re.compile(
            r'(?:tumor\s*size|max\s*diameter|size)[:\s]*([0-9]+(?:\.[0-9]+)?)\s*cm', re.IGNORECASE)
        self._voxel_vol_cm3 = None   # 懒加载(需 plans)
        self._size_logged = False
        self._text_map: dict = {}
        self._text_map_loaded = False



    def _safe_strip_ext(self, fn: str) -> str:
        b = os.path.basename(str(fn))
        if b.endswith(".nii.gz"):
            b = b[:-7]
        else:
            b = os.path.splitext(b)[0]
        return b

    def _strip_mod_suffix(self, s: str) -> str:
        return re.sub(r"_[0-9]{4}$", "", s)

    def _extract_case_id_from_path(self, p: str) -> str:
        stem = self._safe_strip_ext(p)
        stem = self._strip_mod_suffix(stem)
        return stem.split("_")[0]

    def _lazy_load_text_csv(self):
        if self._text_map_loaded:
            return
        self._text_map = {}
        try:
            if os.path.isfile(self.text_csv_path):
                df = pd.read_csv(self.text_csv_path)
                if (self.text_id_col not in df.columns) or (self.text_col not in df.columns):
                    raise RuntimeError(f"CSV must contain columns '{self.text_id_col}' and '{self.text_col}', got {list(df.columns)}")
                df[self.text_id_col] = df[self.text_id_col].astype(str).str.strip()
                df[self.text_col] = df[self.text_col].astype(str).str.strip()
                self._text_map = dict(zip(df[self.text_id_col], df[self.text_col]))
                self.print_to_log_file(f"[TextCSV] loaded {len(self._text_map)} rows from {self.text_csv_path}")
            else:
                self.print_to_log_file(f"[TextCSV] not found: {self.text_csv_path}. Use default_text='{self.text_default}'")
        except Exception as e:
            self.print_to_log_file(f"[TextCSV] failed to load '{self.text_csv_path}': {e}. Use default_text='{self.text_default}'")
            self._text_map = {}
        self._text_map_loaded = True

    def _batch_texts_from_datadict(self, data_dict) -> Optional[List[str]]:
   
        import random
        B = int(data_dict['data'].shape[0])
        texts = [self.text_default] * B

        self._lazy_load_text_csv()

        keys = data_dict.get('keys', None)
        if keys is not None:
            for i, k in enumerate(keys):
                cid = self._strip_mod_suffix(self._safe_strip_ext(k))
                texts[i] = self._text_map.get(cid, self.text_default)
            # === Text Dropout: randomly replace with default (training only) ===
            if self.text_drop_prob > 0 and self.network.training:
                for i in range(B):
                    if random.random() < self.text_drop_prob:
                        texts[i] = self.text_default
            return texts

        props = data_dict.get('properties', None)
        if isinstance(props, (list, tuple)) and len(props) == B:
            for i, p in enumerate(props):
                files = p.get('list_of_data_files', None)
                if isinstance(files, (list, tuple)) and len(files) > 0:
                    cid = self._extract_case_id_from_path(files[0])
                    texts[i] = self._text_map.get(cid, self.text_default)
            return texts


        try:
            lowmap = {str(k).strip().strip("'\"").lower(): v for k, v in self._text_map.items()}
            import re, os.path as osp
            keys = data_dict.get('keys', None)
            props = data_dict.get('properties', None)
            B = int(data_dict['data'].shape[0])

            def _base_from_key_or_prop(i):
                if isinstance(props, (list, tuple)) and i < len(props):
                    p = props[i]
                    if isinstance(p, dict):
                        files = p.get('list_of_data_files', None)
                        if isinstance(files, (list, tuple)) and len(files):
                            b = osp.basename(str(files[0]))
                            if b.endswith(".nii.gz"):
                                b = b[:-7]
                            else:
                                b = osp.splitext(b)[0]
                            return b
        
                if keys is not None and i < len(keys):
                    return str(keys[i])
                return ""

            for i in range(B):
                if texts[i] != self.text_default:
                    continue
                b = _base_from_key_or_prop(i)
                cands = []
                if b:
                    cands += [b, b.split("_")[0]]
                    cands += re.findall(r"\d{6,}", b)
                hit = None
                for c in cands:
                    c = str(c).strip().strip("'\"").lower()
                    if c and c in lowmap:
                        hit = lowmap[c];
                        break
                if hit is not None:
                    texts[i] = hit
        except Exception:
            pass

        return texts

  

    def initialize(self, training=True, force_load_plans=False):
        if not self.was_initialized:
            maybe_mkdir_p(self.output_folder)

            if force_load_plans or (self.plans is None):
                self.load_plans_file()

            self.process_plans(self.plans)
            self.setup_DA_params()

       
            net_numpool = len(self.net_num_pool_op_kernel_sizes)
            weights = np.array([1 / (2 ** i) for i in range(net_numpool)])
            mask = np.array([True] + [True if i < net_numpool - 1 else False for i in range(1, net_numpool)])
            weights[~mask] = 0
            weights = weights / weights.sum()
            self.ds_loss_weights = weights
            self.loss = MultipleOutputLoss2(self.loss, self.ds_loss_weights)

            self.folder_with_preprocessed_data = join(
                self.dataset_directory, self.plans['data_identifier'] + f"_stage{self.stage}"
            )

            if training:
                self.dl_tr, self.dl_val = self.get_basic_generators()
                if self.unpack_data:
                    print("unpacking dataset")
                    unpack_dataset(self.folder_with_preprocessed_data)
                    print("done")
                else:
                    print("INFO: Not unpacking data! Training may be slow.")

                self.tr_gen, self.val_gen = get_moreDA_augmentation(
                    self.dl_tr, self.dl_val,
                    self.data_aug_params['patch_size_for_spatialtransform'],
                    self.data_aug_params,
                    deep_supervision_scales=self.deep_supervision_scales,
                    pin_memory=self.pin_memory,
                    use_nondetMultiThreadedAugmenter=False
                )
                from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter

        
                self.tr_gen, self.val_gen = get_moreDA_augmentation(
                    self.dl_tr, self.dl_val,
                    self.data_aug_params['patch_size_for_spatialtransform'],
                    self.data_aug_params,
                    deep_supervision_scales=self.deep_supervision_scales,
                    pin_memory=self.pin_memory,
                    use_nondetMultiThreadedAugmenter=True 
                )

             
                try:
                    val_transform = getattr(self.val_gen, 'transform', None)
          
                    if hasattr(self.val_gen, "_finish"):
                        self.val_gen._finish()
                    
                    self.val_gen = SingleThreadedAugmenter(self.dl_val, val_transform)
                    self.print_to_log_file(
                        "[DA] validation pipeline -> SingleThreadedAugmenter (no background threads).")
                except Exception as e:
                    self.print_to_log_file(f"[DA] keep multithreaded val_gen due to: {e}")

                self.print_to_log_file("TRAINING KEYS:\n %s" % (str(self.dataset_tr.keys())),
                                       also_print_to_console=False)
                self.print_to_log_file("VALIDATION KEYS:\n %s" % (str(self.dataset_val.keys())),
                                       also_print_to_console=False)

            self.initialize_network()
            self.initialize_optimizer_and_scheduler()

            assert isinstance(self.network, (SegmentationNetwork, nn.DataParallel))
        else:
            self.print_to_log_file('self.was_initialized is True, not running self.initialize again')
        self.was_initialized = True

    def initialize_network(self):
        if self.threeD:
            conv_op = nn.Conv3d
            dropout_op = nn.Dropout3d
            norm_op = nn.InstanceNorm3d
        else:
            conv_op = nn.Conv2d
            dropout_op = nn.Dropout2d
            norm_op = nn.InstanceNorm2d

        norm_op_kwargs = {'eps': 1e-5, 'affine': True}
        dropout_op_kwargs = {'p': 0, 'inplace': True}
        net_nonlin = nn.LeakyReLU
        net_nonlin_kwargs = {'negative_slope': 1e-2, 'inplace': True}

        self.network = Generic_UNet(
            self.num_input_channels, self.base_num_features, self.num_classes,
            len(self.net_num_pool_op_kernel_sizes),
            self.conv_per_stage, 2, conv_op, norm_op, norm_op_kwargs, dropout_op,
            dropout_op_kwargs, net_nonlin, net_nonlin_kwargs,
            True, False, lambda x: x, InitWeights_He(1e-2),
            self.net_num_pool_op_kernel_sizes, self.net_conv_kernel_sizes,
            False, True, True
        )
        if torch.cuda.is_available():
            self.network.cuda()
        self.network.inference_apply_nonlin = softmax_helper


        has_core = all(hasattr(self.network, n) for n in ("sat_text", "sat_pool", "sat_qdec"))
        has_head = hasattr(self.network, "sat_head") or hasattr(self.network, "sat_heads")
        has_sat = bool(getattr(self.network, "use_sat", False) and has_core and has_head)

        heads_list = list(getattr(self.network, "sat_heads", {}).keys()) if hasattr(self.network, "sat_heads") else (
            ["legacy"] if hasattr(self.network, "sat_head") else [])
        u_low = getattr(self.network, "u_low", None)
        u_mid = getattr(self.network, "u_mid", None)
        u_high = getattr(self.network, "u_high", None)
        t2s_on = getattr(self.network, "t2s_enable", None)
        tvc_on = getattr(self.network, "tvc_enable", None)

        self.print_to_log_file(
            f"[SAT] attached: {'YES' if has_sat else 'NO'}; "
            f"heads={heads_list}; u=(low={u_low}, mid={u_mid}, high={u_high}); "
            f"T2S={t2s_on}, TVC={tvc_on}; lambda_sat={self.lambda_sat}"
        )

    def initialize_optimizer_and_scheduler(self):
        assert self.network is not None, "self.initialize_network must be called first"
        # === improvement: separate param group for fine-tuned CLIP layers (lower LR) ===
        clip_lr_scale = float(os.getenv("NNUNET_TEXT_LR_SCALE", "0.01"))
        clip_params = []
        other_params = []
        for name, p in self.network.named_parameters():
            if not p.requires_grad:
                continue
            if "sat_text.encoder." in name:
                clip_params.append(p)
            else:
                other_params.append(p)
        param_groups = [{"params": other_params, "lr": self.initial_lr}]
        if clip_params:
            param_groups.append({"params": clip_params, "lr": self.initial_lr * clip_lr_scale})
            self.print_to_log_file(f"[Optimizer] CLIP fine-tune params: {len(clip_params)}, "
                                   f"LR scale: {clip_lr_scale}")
        self.optimizer = torch.optim.SGD(param_groups, lr=self.initial_lr,
                                         weight_decay=self.weight_decay, momentum=0.99, nesterov=True)
        self.lr_scheduler = None

  

    def run_online_evaluation(self, output, target):
        target = target[0] if isinstance(target, (tuple, list)) else target
        output = output[0] if isinstance(output, (tuple, list)) else output
        return super().run_online_evaluation(output, target)

    def validate(self, do_mirroring: bool = True, use_sliding_window: bool = True,
                 step_size: float = 0.5, save_softmax: bool = True, use_gaussian: bool = True, overwrite: bool = True,
                 validation_folder_name: str = 'validation_raw', debug: bool = False, all_in_gpu: bool = False,
                 segmentation_export_kwargs: dict = None, run_postprocessing_on_folds: bool = True):
        ds = self.network.do_ds
        self.network.do_ds = False
        ret = super().validate(do_mirroring=do_mirroring, use_sliding_window=use_sliding_window, step_size=step_size,
                               save_softmax=save_softmax, use_gaussian=use_gaussian,
                               overwrite=overwrite, validation_folder_name=validation_folder_name, debug=debug,
                               all_in_gpu=all_in_gpu, segmentation_export_kwargs=segmentation_export_kwargs,
                               run_postprocessing_on_folds=run_postprocessing_on_folds)
        self.network.do_ds = ds
        return ret



    def validate_with_texts(self,
                            save_softmax: bool = False,
                            validation_folder_name: str = "validation_raw",
                            overwrite: bool = True,
                            do_mirroring: bool = True,
                            use_sliding_window: bool = True,
                            step_size: float = 0.5,
                            use_gaussian: bool = True,
                            all_in_gpu: bool = False,
                            use_texts: bool = True,
                            text_override=None):
    
        if int(os.getenv("NNUNET_VAL_NO_TEXT", "0")):
            use_texts = False
        if (not use_texts) and (text_override is not None):
            raise ValueError("use_texts=False 时 text_override 不会生效，别同时给这两个参数")


        old_do_ds = getattr(self.network, "do_ds", False)
        self.network.do_ds = False

   
        out_dir = join(self.output_folder, validation_folder_name)
        maybe_mkdir_p(out_dir)


        if hasattr(self, "_lazy_load_text_csv"):
            self._lazy_load_text_csv()
        text_default = getattr(self, "text_default", "The lesion site is colon.")

     
        dset = getattr(self, "dataset_val", None)
        if not dset:
            dset = getattr(self, "dataset", {})
        keys = list(dset.keys())


        def _safe_strip_ext(p: str) -> str:
            b = osp.basename(p)
            return b[:-4] if b.endswith(".npz") else osp.splitext(b)[0]

        def _cid_from_any(k: str, v) -> str:
          
            if isinstance(v, str) and v.endswith(".npz"):
                base = _safe_strip_ext(v)
            elif isinstance(v, dict) and "data_file" in v:
                base = _safe_strip_ext(v["data_file"])
            else:
                base = str(k)
           
            return base.split("_")[0]

        mirror_axes = self.data_aug_params.get("mirror_axes", (0, 1, 2))
        step_size = self.data_aug_params.get("step_size", step_size)

      
        orig_net = self.network
        try:
            for k in keys:
                item = dset[k]
               
                if isinstance(item, str) and item.endswith(".npz"):
                    data_file = item
                    props_file = data_file[:-4] + ".pkl"
                elif isinstance(item, dict):
                  
                    data_file = item.get("data_file") or item.get("data")
                    props_file = item.get("properties_file") or \
                                 (data_file[:-4] + ".pkl" if data_file and data_file.endswith(".npz") else None)
                else:
                    raise RuntimeError(f"[VAL] Unknown dataset entry for key={k}: {type(item)}")

                assert isfile(data_file), f"[VAL] missing npz: {data_file}"
                assert props_file is None or isfile(props_file), f"[VAL] missing pkl: {props_file}"

            
                npz = np.load(data_file)
                if "data" in npz.files:
                    d = npz["data"].astype(np.float32)  # [C, Z, Y, X]（nnU-Net 习惯）
                else:
                  
                    d = list(npz.values())[0].astype(np.float32)
                props = None
                if props_file is not None:
                    with open(props_file, "rb") as f:
                        props = pickle.load(f)

               
                expected_c = getattr(self, "num_input_channels", None)
                if expected_c is None:
                    for m in self.network.modules():
                        if isinstance(m, nn.Conv3d):
                            expected_c = m.in_channels
                            break
                if expected_c is None:
                    raise RuntimeError("[VAL] cannot infer expected input channels")

                C = d.shape[0]
                if C > expected_c:
                    if int(os.getenv("NNUNET_VAL_LOG", "0")):
                        self.print_to_log_file(f"[VAL] drop extra channels: {C} -> {expected_c}")
                    d = d[:expected_c, ...].astype(np.float32)
                elif C < expected_c:
                    if int(os.getenv("NNUNET_VAL_LOG", "0")):
                        self.print_to_log_file(f"[VAL] pad channels: {C} -> {expected_c}")
                    pad = np.zeros((expected_c - C, *d.shape[1:]), dtype=d.dtype)
                    d = np.concatenate([d, pad], axis=0)
               
                if not hasattr(self, "_text_map"):
                    if hasattr(self, "_lazy_load_text_csv"):
                        self._lazy_load_text_csv()
                text_default = getattr(self, "text_default", "The lesion site is colon, with T stage T4a, N stage N0.")

                def _basename_wo_ext(p):
                    b = osp.basename(str(p))
                    return b[:-4] if b.endswith(".npz") else osp.splitext(b)[0]

                def _cid_candidates(k, item, props):
                    cands = []
                  
                    if isinstance(props, dict):
                        for key in ["original_case_identifier", "case_identifier", "case_id", "patient_id", "pid"]:
                            if key in props and props[key]:
                                cands.append(str(props[key]))
               
                    if isinstance(item, str):
                        base = _basename_wo_ext(item)
                        cands += [base, base.split("_")[0]]
                    elif isinstance(item, dict) and ("data_file" in item):
                        base = _basename_wo_ext(item["data_file"])
                        cands += [base, base.split("_")[0]]
         
                    cands += [str(k), _basename_wo_ext(k)]
                  
                    for s in list(cands):
                        m = re.findall(r"\d{6,}", s)
                        cands += m
              
                    normed = []
                    for s in cands:
                        s = str(s).strip().strip("'\"").lower()
                        if s:
                            normed.append(s)
                    seen = set();
                    uniq = []
                    for s in normed:
                        if s not in seen:
                            seen.add(s);
                            uniq.append(s)
                    return uniq

                cid_list = _cid_candidates(k, item, props)
                txt = None
                hit_key = None
                if hasattr(self, "_text_map") and isinstance(self._text_map, dict):
                    if not hasattr(self, "_text_map_lower"):
                        self._text_map_lower = {str(kk).strip().strip("'\"").lower(): vv for kk, vv in
                                                self._text_map.items()}
                    for cand in cid_list:
                        if cand in self._text_map_lower:
                            txt = self._text_map_lower[cand]
                            hit_key = cand
                            break
                if txt is None:
                    txt = text_default

                override_tag = ""
                if text_override is not None:
                    if isinstance(text_override, str):
                        txt = text_override
                        override_tag = " [OVERRIDE=const]"
                    else:
                        if not hasattr(self, "_override_map_lower"):
                            self._override_map_lower = {
                                str(kk).strip().strip("'\"").lower(): vv for kk, vv in text_override.items()}
                        for cand in cid_list:
                            if cand in self._override_map_lower:
                                txt = self._override_map_lower[cand]
                                override_tag = f" [OVERRIDE=map:{cand}]"
                                break
                        else:
                            raise RuntimeError(
                                f"[VAL] text_override 是 dict 但 case {k} 没匹配上任何候选 id {cid_list[:4]}；"
                                f"为避免静默退回真实文本，这里直接报错")

                # import pdb
                # pdb.set_trace()

                mode_tag = "NO-TEXT" if not use_texts else "TEXT"
                self.print_to_log_file(
                    f"[VAL][{mode_tag}] case={k} cands={cid_list[:4]} -> hit={'YES' if hit_key else 'NO'}"
                    f"{override_tag} use='{(txt if isinstance(txt, str) else str(txt))[:64]}'"
                    + ("  (texts=None，文本分支不参与推理)" if not use_texts else "")
                )
                text_ensemble_n = int(os.getenv("NNUNET_TEXT_ENSEMBLE", "1"))
                orig_forward = self.network.forward

                if not use_texts:
                    def _forward_with_texts(self_net, x, *f_args, **f_kwargs):
                        f_kwargs = dict(f_kwargs) if f_kwargs else {}
                        f_kwargs['texts'] = None
                        out = orig_forward(x, *f_args, **f_kwargs)
                        if isinstance(out, (tuple, list)):
                            out = out[0]
                        elif isinstance(out, dict):
                            out = out.get('seg', next(iter(out.values())))
                        import torch
                        if not isinstance(out, torch.Tensor):
                            raise TypeError(f"[VAL] forward must return Tensor, got {type(out)}")
                        return out
                elif text_ensemble_n > 1 and txt != text_default:
                    text_variants = [txt, text_default]
                    # add shortened variant if possible
                    import re as _re
                    short = _re.sub(r',\s*(tumor size|Degree of).*', '', txt).strip().rstrip(',')
                    if short != txt:
                        text_variants.insert(1, short)
                    text_variants = text_variants[:text_ensemble_n]

                    def _forward_with_texts(self_net, x, *f_args, **f_kwargs):
                        preds = []
                        for tv in text_variants:
                            kw = dict(f_kwargs) if f_kwargs else {}
                            kw['texts'] = [tv] * x.shape[0]
                            out = orig_forward(x, *f_args, **kw)
                            if isinstance(out, (tuple, list)):
                                out = out[0]
                            preds.append(out)
                        return sum(preds) / len(preds)
                else:
                    def _forward_with_texts(self_net, x, *f_args, **f_kwargs):
                        if f_kwargs is None:
                            f_kwargs = {}
                        if ('texts' not in f_kwargs) or (f_kwargs['texts'] is None):
                            B = x.shape[0]
                            f_kwargs = dict(f_kwargs)
                            f_kwargs['texts'] = [txt] * B
                        out = orig_forward(x, *f_args, **f_kwargs)
                        # 只保留主 logits
                        if isinstance(out, (tuple, list)):
                            out = out[0]
                        elif isinstance(out, dict):
                            out = out.get('seg', next(iter(out.values())))
                        import torch
                        if not isinstance(out, torch.Tensor):
                            raise TypeError(f"[VAL] forward must return Tensor, got {type(out)}")
                        return out

                self.network.forward = types.MethodType(_forward_with_texts, self.network)
             

                try:
                    seg, softmax = self.predict_preprocessed_data_return_seg_and_softmax(
                        d,
                        do_mirroring=do_mirroring,
                        mirror_axes=mirror_axes,
                        use_sliding_window=use_sliding_window,
                        step_size=step_size,
                        use_gaussian=use_gaussian,
                        all_in_gpu=all_in_gpu,
                        mixed_precision=self.fp16
                    )
                finally:
                    self.network.forward = orig_forward
                    if hasattr(self.network, "_val_dbg_printed"):
                        delattr(self.network, "_val_dbg_printed")

               
                transpose_forward = self.plans.get("transpose_forward")
                if transpose_forward is not None:
                    transpose_backward = self.plans.get("transpose_backward")
                    softmax = softmax.transpose([0] + [i + 1 for i in transpose_backward])

                out_nii = join(out_dir, f"{cid_list[0]}.nii.gz")  # 用首候选命名
                region_class_order = getattr(self, "regions_class_order", None)
                npz_file = (out_nii[:-7] + ".npz") if save_softmax else None
                sig = inspect.signature(save_segmentation_nifti_from_softmax)
                accepted = set(sig.parameters.keys())

                kwargs = {
                    "interpolation_order": 1,
                    "region_class_order": region_class_order,
                    "seg_postprocess_fn": None,
                    "seg_postprocess_args": None,
                    "npz_file": npz_file,
                    "order_z": None,
                    "force_separate_z": None,
                    "order_z_is_anisotropic": None,
                }
           
                call_kwargs = {k: v for k, v in kwargs.items() if k in accepted and v is not None}


                save_segmentation_nifti_from_softmax(softmax, out_nii, props, **call_kwargs)


            self.print_to_log_file("[VAL] offline validation with texts finished.")
            return out_dir

        finally:
            self.network = orig_net
            self.network.do_ds = old_do_ds

    def predict_preprocessed_data_return_seg_and_softmax(
            self, data: np.ndarray, do_mirroring: bool = True, mirror_axes: Tuple[int] = None,
            use_sliding_window: bool = True, step_size: float = 0.5, use_gaussian: bool = True,
            pad_border_mode: str = 'constant', pad_kwargs: dict = None, all_in_gpu: bool = False,
            verbose: bool = True, mixed_precision=True) -> Tuple[np.ndarray, np.ndarray]:
        ds = self.network.do_ds
        self.network.do_ds = False
        ret = super().predict_preprocessed_data_return_seg_and_softmax(
            data, do_mirroring=do_mirroring, mirror_axes=mirror_axes, use_sliding_window=use_sliding_window,
            step_size=step_size, use_gaussian=use_gaussian, pad_border_mode=pad_border_mode, pad_kwargs=pad_kwargs,
            all_in_gpu=all_in_gpu, verbose=verbose, mixed_precision=mixed_precision
        )
        self.network.do_ds = ds
        return ret

 
    def _unpack_forward_out(self, out):
        if isinstance(out, tuple) and len(out) == 2:
            seg_out, aux = out
            if torch.is_tensor(aux):
                return seg_out, {"sat_logits": {"high": aux}, "tvc_cache": None}
            return seg_out, aux
        else:
            return out, None

  

    _DIAM_RE = re.compile(r'(?:tumor\s*size|max\s*diameter|size)[:\s]*([0-9]+(?:\.[0-9]+)?)\s*cm', re.IGNORECASE)
    _TSTAGE_RE = re.compile(r'\bT\s*(?:stage\s*)?T?([1-4])', re.IGNORECASE)

    def _parse_diameter_cm(self, text: str):
        if not text:
            return None
        m = self._DIAM_RE.search(text)
        if m:
            try:
                return float(m.group(1))
            except Exception:
                return None
        return None

    def _granularity_bin(self, text: str) -> int:
        cm = self._parse_diameter_cm(text)
        if cm is not None:
            if cm < self.gran_small_max_cm:
                return 0
            if cm >= self.gran_large_min_cm:
                return 2
            return 1

        m = self._TSTAGE_RE.search(text or "")
        if m:
            t = int(m.group(1))
            return 2 if t >= 4 else (0 if t <= 2 else 1)
        return -1

    def _scale_key_for_bin(self, bin_idx: int):
        if bin_idx < 0 or self.gran_mode in ("off", "uniform"):
            return None
        if self.gran_mode == "match":
            return {2: "low", 1: "mid", 0: "high"}.get(bin_idx, None)
        if self.gran_mode == "reverse":
            return {2: "high", 1: "mid", 0: "low"}.get(bin_idx, None)
        return None

    def _batch_granularity_bins(self, texts, gt_bin):
        B = gt_bin.shape[0]
        if self.gran_source == "mask":
            fg = gt_bin.reshape(B, -1).sum(dim=1) 
            thr = self.gran_mask_vox
            bins = [-1] * B
            if thr > 0:
                for b in range(B):
                    v = float(fg[b])
                    bins[b] = -1 if v <= 0 else (2 if v >= thr else 0)
                info_thr = thr
            else:
                valid = sorted([i for i in range(B) if float(fg[i]) > 0],
                               key=lambda i: float(fg[i]))
                info_thr = 0.0
                if len(valid) >= 2:
                    half = len(valid) // 2
                    for rank, i in enumerate(valid):
                        bins[i] = 0 if rank < half else 2   
                    info_thr = float(fg[valid[half]])
                elif len(valid) == 1:
                    bins[valid[0]] = 2                   
            return bins, {"thr_vox": info_thr, "fg": [int(x) for x in fg.tolist()]}
        else:
            bins = [self._granularity_bin(texts[i]) if (texts is not None and i < len(texts)) else -1
                    for i in range(B)]
            return bins, {"thr_vox": None, "fg": None}

    def _compute_sat_loss_maybe(self, aux, target_ds, texts=None):
      
        if aux is None or aux.get("sat_logits", None) is None:
            return None

        y = target_ds[0] if isinstance(target_ds, (list, tuple)) else target_ds
        gt_bin = self._as_binary_foreground(y)  # [B, D, H, W]

   
        if self.gran_mode == "off":
            loss_list = []
            for k, logits in aux["sat_logits"].items():
                if logits is None:
                    continue
                B, Lq, d, h, w = logits.shape
                gt_rs = F.interpolate(gt_bin.unsqueeze(1).float(), size=(d, h, w), mode='nearest')
                gt_rep = gt_rs.repeat(1, Lq, 1, 1, 1)
                if self.sat_pos_weight_max > 1.0:
                    fg_ratio = gt_rep.sum() / max(gt_rep.numel(), 1)
                    pw = ((1.0 - fg_ratio) / (fg_ratio + 1e-8)).clamp(1.0, self.sat_pos_weight_max)
                    loss = F.binary_cross_entropy_with_logits(logits, gt_rep, pos_weight=pw, reduction='mean')
                else:
                    loss = F.binary_cross_entropy_with_logits(logits, gt_rep, reduction='mean')
                loss_list.append(loss)
            return (sum(loss_list) / len(loss_list)) if len(loss_list) else None


        avail_keys = [k for k, v in aux["sat_logits"].items() if v is not None]
        if len(avail_keys) == 0:
            return None
        B = next(iter(aux["sat_logits"].values())).shape[0]

        bins, gran_info = self._batch_granularity_bins(texts, gt_bin)
        focus = [self._scale_key_for_bin(b) for b in bins]
        focus = [(f if (f in avail_keys) else None) for f in focus]

     
        device = gt_bin.device
        weights = {}
        for k in avail_keys:
            wk = torch.empty(B, device=device)
            for b in range(B):
                if focus[b] is None:
                    wk[b] = 1.0                
                else:
                    wk[b] = 1.0 if (k == focus[b]) else self.gran_off_weight
            weights[k] = wk

        num = gt_bin.new_zeros(())
        den = gt_bin.new_zeros(())
        for k in avail_keys:
            logits = aux["sat_logits"][k]
            Bk, Lq, d, h, w = logits.shape
            gt_rs = F.interpolate(gt_bin.unsqueeze(1).float(), size=(d, h, w), mode='nearest')
            gt_rep = gt_rs.repeat(1, Lq, 1, 1, 1)
            if self.sat_pos_weight_max > 1.0:
                fg_ratio = gt_rep.sum() / max(gt_rep.numel(), 1)
                pw = ((1.0 - fg_ratio) / (fg_ratio + 1e-8)).clamp(1.0, self.sat_pos_weight_max)
                per = F.binary_cross_entropy_with_logits(logits, gt_rep, pos_weight=pw, reduction='none')
            else:
                per = F.binary_cross_entropy_with_logits(logits, gt_rep, reduction='none')
            per_sample = per.mean(dim=(1, 2, 3, 4))   # [B]
            wk = weights[k]
            num = num + (wk * per_sample).sum()
            den = den + wk.sum()

     
        if not self._gran_logged:
            self._gran_logged = True
            dist = {b: bins.count(b) for b in sorted(set(bins))}
            extra = (f"src=mask thr={gran_info['thr_vox']:.0f}vox fg={gran_info['fg']}"
                     if self.gran_source == "mask"
                     else f"src=text small<{self.gran_small_max_cm}cm large>={self.gran_large_min_cm}cm")
            self.print_to_log_file(
                f"[GRAN] mode={self.gran_mode} {extra} off_w={self.gran_off_weight} | "
                f"first-batch bins(2=大/1=中/0=小/-1=未知)={dist} | avail_scales={avail_keys}")

        if float(den) <= 0:
            return None
        return num / den

    def _as_binary_foreground(self, y):
        if y.ndim == 5:
            B, C, D, H, W = y.shape
            if C == 1:
                return (y[:, 0] > 0).float()
            else:
                return (y[:, 1:].sum(dim=1) > 0).float() if self.sat_foreground_any else (y[:, 1] > 0).float()
        elif y.ndim == 4:
            return (y > 0).float()
        else:
            raise RuntimeError(f"[SAT] Unexpected target shape: {y.shape}")


    def _voxel_vol(self):
        if self._voxel_vol_cm3 is None:
            try:
                sp = self.plans['plans_per_stage'][self.stage]['current_spacing']
                self._voxel_vol_cm3 = float(np.prod([float(s) for s in sp])) / 1000.0
            except Exception:
                self._voxel_vol_cm3 = 0.0028   
        return self._voxel_vol_cm3

    @staticmethod
    def _tumor_touches_border(mask3d):

        if mask3d.sum() == 0:
            return True
        return bool(mask3d[0].any() or mask3d[-1].any() or
                    mask3d[:, 0].any() or mask3d[:, -1].any() or
                    mask3d[:, :, 0].any() or mask3d[:, :, -1].any())

    def _compute_size_consistency_maybe(self, seg_out, texts, target_ds):
       
        if self.lambda_size <= 0 or texts is None:
            return None
        probs = seg_out[0] if isinstance(seg_out, (list, tuple)) else seg_out
        if probs.dim() != 5 or probs.shape[1] <= self.size_tumor_cls:
            return None
        y = target_ds[0] if isinstance(target_ds, (list, tuple)) else target_ds
        if y.dim() == 5:
            y = y[:, 0]
        gt_tumor = (y == self.size_tumor_cls)            # [B,D,H,W] bool

        p_tumor = probs[:, self.size_tumor_cls]          # [B,D,H,W] soft prob
        vvol = self._voxel_vol()
        B = p_tumor.shape[0]
        losses, dbg = [], []
        for b in range(B):
            m = self._size_re.search(texts[b] or "")
            if not m:
                continue
            if self._tumor_touches_border(gt_tumor[b]): 
                continue
            d_rep = float(m.group(1))                  
            v_pred = p_tumor[b].sum() * vvol           
        
            d_pred = 2.0 * (3.0 * v_pred / (4.0 * 3.141592653589793)).clamp(min=1e-8) ** (1.0 / 3.0)
            d_pred = d_pred * self.size_calib
            losses.append(F.huber_loss(d_pred, d_pred.new_tensor(d_rep), delta=self.size_huber))
            dbg.append((float(d_pred.detach()), d_rep))

        if not self._size_logged and len(dbg) > 0:
            self._size_logged = True
            pairs = ", ".join(f"pred={p:.2f}/rep={r:.2f}" for p, r in dbg[:4])
            self.print_to_log_file(
                f"[SIZE] consistency active | voxel_vol={vvol:.5f}cm3 calib={self.size_calib} "
                f"active_in_first_batch={len(dbg)}/{B} | {pairs}")
        if len(losses) == 0:
            return None
        return sum(losses) / len(losses)


    def _tvc_one_scale(self, pixP, tok, aH, gt_bin_full, target_ds, sct_attn=None):
     
        B, P, D, H, W = pixP.shape
        gt_bin = F.interpolate(gt_bin_full.unsqueeze(1).float(), size=(D, H, W), mode='nearest').squeeze(1)

        N = D * H * W
        pix_flat = pixP.view(B, P, N)
        gt_flat = gt_bin.view(B, N)
        use_sct_anchor = (sct_attn is not None) and (sct_attn.dim() == 3) and (sct_attn.shape[-1] == N)

        # === dynamic hard-neg schedule ===
        drop_k = self.tvc_drop_hardk
        if self.tvc_dynamic_hardk and hasattr(self, 'epoch') and self.max_num_epochs > 0:
            progress = self.epoch / self.max_num_epochs
            drop_k = int(self.tvc_drop_hardk * max(0.3, 1.0 - 0.7 * progress))

        losses = []
        for b in range(B):
            topk = min(self.tvc_top_tokens, tok.shape[1])
            pos_mask_b = (gt_flat[b] > 0)
            if use_sct_anchor and pos_mask_b.any():
                beta = sct_attn[b][:, pos_mask_b].sum(dim=1)     # [L]
                idx_tok = torch.topk(beta, k=topk, dim=0, largest=True).indices
            else:
                idx_tok = torch.topk(aH[b], k=topk, dim=0, largest=True).indices
            q = tok[b, idx_tok, :]
            q = F.normalize(q, dim=-1)

            sim = torch.mm(q, pix_flat[b])
            pos_idx = (gt_flat[b] > 0).nonzero(as_tuple=False).view(-1)
            neg_idx = (gt_flat[b] == 0).nonzero(as_tuple=False).view(-1)
            if pos_idx.numel() == 0 or neg_idx.numel() == 0:
                continue

            kpos = min(self.tvc_pos_k, pos_idx.numel())
            knew = min(self.tvc_neg_k, neg_idx.numel())
            pos_idx = pos_idx[torch.randperm(pos_idx.numel(), device=pos_idx.device)[:kpos]]
            neg_idx = neg_idx[torch.randperm(neg_idx.numel(), device=neg_idx.device)[:knew]]

            sim_neg = sim[:, neg_idx]
            if drop_k > 0 and sim_neg.shape[1] > drop_k:
                vals, order = torch.sort(sim_neg, dim=1, descending=True)
                keep = order[:, drop_k:]
                sim_neg = vals.gather(1, keep)

            sim_pos = sim[:, pos_idx]
            tau = self.tvc_tau
            num = torch.exp(sim_pos / tau).sum(dim=1)
            den = num + torch.exp(sim_neg / tau).sum(dim=1)
            losses.append(-torch.log(num / (den + 1e-8)).mean())

        return losses

    def _compute_dense_tv_contrast_maybe(self, aux, target_ds):
        if (aux is None) or (aux.get("tvc_cache", None) is None) or (not self.tvc_enable):
            return None
        cache = aux["tvc_cache"]
        tok = cache.get("tokens_norm", None)
        aH = cache.get("alpha_high", None)
        if tok is None:
            return None

        y = target_ds[0] if isinstance(target_ds, (list, tuple)) else target_ds
        gt_bin_full = self._as_binary_foreground(y)

        losses = []

        dvc_full_keys = sorted([k for k in cache.keys() if k.startswith("dvc_pixP_")])

        if not dvc_full_keys:
            # high-scale TVC (classic path, if present)
            if cache.get("pixP", None) is not None:
                losses.extend(self._tvc_one_scale(cache["pixP"], tok, aH, gt_bin_full, target_ds,
                                                  sct_attn=cache.get("sct_attn_high", None)))

            # === multi-scale TVC (optional, classic mid/low) ===
            if self.tvc_multiscale:
                for extra_key in ["pixP_mid", "pixP_low"]:
                    if extra_key in cache and cache[extra_key] is not None:
                        alpha_key = extra_key.replace("pixP_", "alpha_")
                        aE = cache.get(alpha_key, aH)
                        sct_key = extra_key.replace("pixP_", "sct_attn_")
                        losses.extend(self._tvc_one_scale(cache[extra_key], tok, aE, gt_bin_full, target_ds,
                                                          sct_attn=cache.get(sct_key, None)))
        else:
            # === full-layer DVC (NNUNET_DVC_STAGES): 独立逐层投影，独占路径避免与经典路径重复计 ===
            for k in dvc_full_keys:
                u = k[len("dvc_pixP_"):]
                pixP_u = cache[k]
                if pixP_u is None:
                    continue
                aE = cache.get(f"dvc_alpha_{u}", aH)
                sct_u = cache.get(f"sct_attn_layer_{u}", None)
                losses.extend(self._tvc_one_scale(pixP_u, tok, aE, gt_bin_full, target_ds, sct_attn=sct_u))

        if len(losses) == 0:
            return None
        return sum(losses) / len(losses)

   

    def run_iteration(self, data_generator, do_backprop=True, run_online_evaluation=False):
        data_dict = next(data_generator)
        data = data_dict['data']
        target = data_dict['target']

        data = maybe_to_torch(data)
        target = maybe_to_torch(target)
        if torch.cuda.is_available():
            data = to_cuda(data)
            target = to_cuda(target)

 
        texts = self._batch_texts_from_datadict(data_dict)

        self.optimizer.zero_grad()

    
        if self.fp16:
            with autocast():
                out = self.network(data, texts=texts)
                del data
                seg_out, aux = self._unpack_forward_out(out)  # === add ===
                target_ds = self._ensure_ds_targets(target, seg_out)
                l_seg = self.loss(seg_out, target_ds)
                l_sat = self._compute_sat_loss_maybe(aux, target_ds, texts)  # === add ===
                l_tvc = self._compute_dense_tv_contrast_maybe(aux, target_ds)  # === add ===
                l_size = self._compute_size_consistency_maybe(seg_out, texts, target_ds)  # 方向1
                l_total = l_seg + (self.lambda_sat * l_sat if l_sat is not None else 0.0) + \
                          (self.lambda_tvc * l_tvc if l_tvc is not None else 0.0) + \
                          (self.lambda_size * l_size if l_size is not None else 0.0)

            if do_backprop:
                self.amp_grad_scaler.scale(l_total).backward()
                self.amp_grad_scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
                self.amp_grad_scaler.step(self.optimizer)
                self.amp_grad_scaler.update()
        else:
            out = self.network(data, texts=texts)
            del data
            seg_out, aux = self._unpack_forward_out(out)  # === add ===
            target_ds = self._ensure_ds_targets(target, seg_out)
            l_seg = self.loss(seg_out, target_ds)
            l_sat = self._compute_sat_loss_maybe(aux, target_ds, texts)  # === add ===
            l_tvc = self._compute_dense_tv_contrast_maybe(aux, target_ds)  # === add ===
            l_size = self._compute_size_consistency_maybe(seg_out, texts, target_ds)  # 方向1
            l_total = l_seg + (self.lambda_sat * l_sat if l_sat is not None else 0.0) + \
                      (self.lambda_tvc * l_tvc if l_tvc is not None else 0.0) + \
                      (self.lambda_size * l_size if l_size is not None else 0.0)

            if do_backprop:
                l_total.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
                self.optimizer.step()

        if run_online_evaluation:
            self.run_online_evaluation(seg_out, target_ds)

        return l_total.detach().cpu().numpy()

  

    def _compute_sat_loss_if_any(self, sat_logits, target):
      
        if sat_logits is None:
            return None

     
        y = target[0] if isinstance(target, (list, tuple)) else target
       
        if y.ndim == 5:
            B, C, D, H, W = y.shape
            if C == 1:
                gt_bin = (y[:, 0] > 0).float()  # [B,D,H,W]
            else:
                if self.sat_foreground_any:
                    gt_bin = (y[:, 1:].sum(dim=1) > 0).float()  # 合并所有非0类
                else:
                    gt_bin = (y[:, 1] > 0).float()  # 只用 class-1 作为前景
        elif y.ndim == 4:
            gt_bin = (y > 0).float()
        else:
            raise RuntimeError(f"[SAT] Unexpected target shape: {y.shape}")

        B2, L2 = sat_logits.shape[:2]
        assert gt_bin.shape[0] == B2, f"[SAT] batch mismatch: GT={gt_bin.shape[0]} vs logits={B2}"
        gt_rep = gt_bin.unsqueeze(1).repeat(1, L2, 1, 1, 1)

        return F.binary_cross_entropy_with_logits(sat_logits, gt_rep, reduction='mean')


    def _ensure_ds_targets(self, target, seg_out):
       
        if isinstance(target, (list, tuple)):
            return target

      
        outs = seg_out if isinstance(seg_out, (list, tuple)) else [seg_out]

       
        orig_dtype = target.dtype
        is_channel_first = (target.ndim == outs[0].ndim)  
        ds_list = []
        for o in outs:
            _, _, *sp = o.shape  
            if target.ndim == len(sp) + 2:  # [B,1,D,H,W]
                y = F.interpolate(target.float(), size=sp, mode='nearest')
            elif target.ndim == len(sp) + 1:  # [B,D,H,W]
                y = F.interpolate(target.unsqueeze(1).float(), size=sp, mode='nearest').squeeze(1)
            else:
                raise RuntimeError(f"[DS] Unexpected target shape: {target.shape}")
            ds_list.append(y.to(orig_dtype))

        return ds_list

  

    def do_split(self):
        if self.fold == "all":
            tr_keys = val_keys = list(self.dataset.keys())
        else:
            splits_file = join(self.dataset_directory, "splits_final.pkl")

            if not isfile(splits_file):
                self.print_to_log_file("Creating new 5-fold cross-validation split...")
                splits = []
                all_keys_sorted = np.sort(list(self.dataset.keys()))
                kfold = KFold(n_splits=5, shuffle=True, random_state=12345)
                for i, (train_idx, test_idx) in enumerate(kfold.split(all_keys_sorted)):
                    train_keys = np.array(all_keys_sorted)[train_idx]
                    test_keys = np.array(all_keys_sorted)[test_idx]
                    splits.append(OrderedDict())
                    splits[-1]['train'] = train_keys
                    splits[-1]['val'] = test_keys
                save_pickle(splits, splits_file)
            else:
                self.print_to_log_file("Using splits from existing split file:", splits_file)
                splits = load_pickle(splits_file)
                self.print_to_log_file("The split file contains %d splits." % len(splits))

            self.print_to_log_file("Desired fold for training: %d" % self.fold)
            if self.fold < len(splits):
                tr_keys = splits[self.fold]['train']
                val_keys = splits[self.fold]['val']
                self.print_to_log_file("This split has %d training and %d validation cases."
                                       % (len(tr_keys), len(val_keys)))
            else:
                self.print_to_log_file("INFO: You requested fold %d for training but splits "
                                       "contain only %d folds. I am now creating a "
                                       "random (but seeded) 80:20 split!" % (self.fold, len(splits)))
                rnd = np.random.RandomState(seed=12345 + self.fold)
                keys = np.sort(list(self.dataset.keys()))
                idx_tr = rnd.choice(len(keys), int(len(keys) * 0.8), replace=False)
                idx_val = [i for i in range(len(keys)) if i not in idx_tr]
                tr_keys = [keys[i] for i in idx_tr]
                val_keys = [keys[i] for i in idx_val]
                self.print_to_log_file("This random 80:20 split has %d training and %d validation cases."
                                       % (len(tr_keys), len(val_keys)))

        tr_keys.sort()
        val_keys.sort()
        self.dataset_tr = OrderedDict()
        for i in tr_keys:
            self.dataset_tr[i] = self.dataset[i]
        self.dataset_val = OrderedDict()
        for i in val_keys:
            self.dataset_val[i] = self.dataset[i]

    def setup_DA_params(self):
        self.deep_supervision_scales = [[1, 1, 1]] + list(list(i) for i in 1 / np.cumprod(
            np.vstack(self.net_num_pool_op_kernel_sizes), axis=0))[:-1]

        if self.threeD:
            self.data_aug_params = default_3D_augmentation_params
            self.data_aug_params['rotation_x'] = (-30. / 360 * 2. * np.pi, 30. / 360 * 2. * np.pi)
            self.data_aug_params['rotation_y'] = (-30. / 360 * 2. * np.pi, 30. / 360 * 2. * np.pi)
            self.data_aug_params['rotation_z'] = (-30. / 360 * 2. * np.pi, 30. / 360 * 2. * np.pi)
            if self.do_dummy_2D_aug:
                self.data_aug_params["dummy_2D"] = True
                self.print_to_log_file("Using dummy2d data augmentation")
                self.data_aug_params["elastic_deform_alpha"] = default_2D_augmentation_params["elastic_deform_alpha"]
                self.data_aug_params["elastic_deform_sigma"] = default_2D_augmentation_params["elastic_deform_sigma"]
                self.data_aug_params["rotation_x"] = default_2D_augmentation_params["rotation_x"]
        else:
            self.do_dummy_2D_aug = False
            if max(self.patch_size) / min(self.patch_size) > 1.5:
                default_2D_augmentation_params['rotation_x'] = (-15. / 360 * 2. * np.pi, 15. / 360 * 2. * np.pi)
            self.data_aug_params = default_2D_augmentation_params

        self.data_aug_params["mask_was_used_for_normalization"] = self.use_mask_for_norm

        if self.do_dummy_2D_aug:
            self.basic_generator_patch_size = get_patch_size(self.patch_size[1:],
                                                             self.data_aug_params['rotation_x'],
                                                             self.data_aug_params['rotation_y'],
                                                             self.data_aug_params['rotation_z'],
                                                             self.data_aug_params['scale_range'])
            self.basic_generator_patch_size = np.array([self.patch_size[0]] + list(self.basic_generator_patch_size))
        else:
            self.basic_generator_patch_size = get_patch_size(self.patch_size, self.data_aug_params['rotation_x'],
                                                             self.data_aug_params['rotation_y'],
                                                             self.data_aug_params['rotation_z'],
                                                             self.data_aug_params['scale_range'])

        self.data_aug_params["scale_range"] = (0.7, 1.4)
        self.data_aug_params["do_elastic"] = False
        self.data_aug_params['selected_seg_channels'] = [0]
        self.data_aug_params['patch_size_for_spatialtransform'] = self.patch_size
        self.data_aug_params["num_cached_per_thread"] = 1

    def maybe_update_lr(self, epoch=None):
        if epoch is None:
            ep = self.epoch + 1
        else:
            ep = epoch
        self.optimizer.param_groups[0]['lr'] = poly_lr(ep, self.max_num_epochs, self.initial_lr, 0.9)
        self.print_to_log_file("lr:", np.round(self.optimizer.param_groups[0]['lr'], decimals=6))

    def on_epoch_end(self):
        super().on_epoch_end()
        continue_training = self.epoch < self.max_num_epochs
        if self.epoch == 100:
            if self.all_val_eval_metrics[-1] == 0:
                self.optimizer.param_groups[0]["momentum"] = 0.95
                self.network.apply(InitWeights_He(1e-2))
                self.print_to_log_file(
                    "At epoch 100, mean foreground Dice was 0. Reducing momentum to 0.95 and reinitializing weights.")
        return continue_training

    def run_training(self):
        self.maybe_update_lr(self.epoch)
        ds = self.network.do_ds
        self.network.do_ds = True
        try:
            ret = super().run_training()
            return ret
        finally:
        
            for name in ("tr_gen", "val_gen", "dl_tr", "dl_val"):
                gen = getattr(self, name, None)
                if gen is None:
                    continue
    
                try:
                    if hasattr(gen, "pin_memory"):
                        gen.pin_memory = False
                except Exception:
                    pass
          
                try:
                    if hasattr(gen, "abort_event"):
                        gen.abort_event.set()
                except Exception:
                    pass
        
                try:
                    if hasattr(gen, "_finish"):
                        gen._finish()
                except Exception as e:
                    self.print_to_log_file(f"[DA] finish {name} got: {e}")
            self.network.do_ds = ds

