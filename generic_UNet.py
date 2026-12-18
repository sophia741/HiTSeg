# -*- coding: utf-8 -*-
from copy import deepcopy
from nnunet.utilities.nd_softmax import softmax_helper
from torch import nn
import torch
import numpy as np
from nnunet.network_architecture.initialization import InitWeights_He
from nnunet.network_architecture.neural_network import SegmentationNetwork
import torch.nn.functional as F
from typing import Optional, List
import os
import re

# === SAT 模块：相对导入（确保本目录下有 sat_attach.py 与 __init__.py） ===
from .sat_attach import (
    SATTextEncoder, MultiScalePool, SATQueryDecoder, SATDotProductHead, TokenToScaleRouter, CrossAttnFuse, ScaleCondText, ScaleCondTextConcat, ScaleCondTextDot, ScaleCondTextQCat, ScaleCondQueryConcat, SemQueryXAttn, DecQueryXAttn, QueryCrossInject
)


class ConvDropoutNormNonlin(nn.Module):
    def __init__(self, input_channels, output_channels,
                 conv_op=nn.Conv2d, conv_kwargs=None,
                 norm_op=nn.BatchNorm2d, norm_op_kwargs=None,
                 dropout_op=nn.Dropout2d, dropout_op_kwargs=None,
                 nonlin=nn.LeakyReLU, nonlin_kwargs=None):
        super().__init__()
        if nonlin_kwargs is None:
            nonlin_kwargs = {'negative_slope': 1e-2, 'inplace': True}
        if dropout_op_kwargs is None:
            dropout_op_kwargs = {'p': 0.5, 'inplace': True}
        if norm_op_kwargs is None:
            norm_op_kwargs = {'eps': 1e-5, 'affine': True, 'momentum': 0.1}
        if conv_kwargs is None:
            conv_kwargs = {'kernel_size': 3, 'stride': 1, 'padding': 1, 'dilation': 1, 'bias': True}

        self.nonlin = nonlin
        self.nonlin_kwargs = nonlin_kwargs
        self.dropout_op = dropout_op
        self.dropout_op_kwargs = dropout_op_kwargs
        self.norm_op = norm_op
        self.norm_op_kwargs = norm_op_kwargs
        self.conv_op = conv_op
        self.conv_kwargs = conv_kwargs

        self.conv = self.conv_op(input_channels, output_channels, **self.conv_kwargs)
        self.dropout = self.dropout_op(**self.dropout_op_kwargs) if (self.dropout_op is not None
                                                                     and self.dropout_op_kwargs.get('p', 0) > 0) else None
        self.instnorm = self.norm_op(output_channels, **self.norm_op_kwargs)
        self.lrelu = self.nonlin(**self.nonlin_kwargs)

    def forward(self, x):
        x = self.conv(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.lrelu(self.instnorm(x))


class ConvDropoutNonlinNorm(ConvDropoutNormNonlin):
    def forward(self, x):
        x = self.conv(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.instnorm(self.lrelu(x))


class StackedConvLayers(nn.Module):
    def __init__(self, input_feature_channels, output_feature_channels, num_convs,
                 conv_op=nn.Conv2d, conv_kwargs=None,
                 norm_op=nn.BatchNorm2d, norm_op_kwargs=None,
                 dropout_op=nn.Dropout2d, dropout_op_kwargs=None,
                 nonlin=nn.LeakyReLU, nonlin_kwargs=None, first_stride=None, basic_block=ConvDropoutNormNonlin):
        self.input_channels = input_feature_channels
        self.output_channels = output_feature_channels

        if nonlin_kwargs is None:
            nonlin_kwargs = {'negative_slope': 1e-2, 'inplace': True}
        if dropout_op_kwargs is None:
            dropout_op_kwargs = {'p': 0.5, 'inplace': True}
        if norm_op_kwargs is None:
            norm_op_kwargs = {'eps': 1e-5, 'affine': True, 'momentum': 0.1}
        if conv_kwargs is None:
            conv_kwargs = {'kernel_size': 3, 'stride': 1, 'padding': 1, 'dilation': 1, 'bias': True}

        self.nonlin = nonlin
        self.nonlin_kwargs = nonlin_kwargs
        self.dropout_op = dropout_op
        self.dropout_op_kwargs = dropout_op_kwargs
        self.norm_op = norm_op
        self.norm_op_kwargs = norm_op_kwargs
        self.conv_op = conv_op

        if first_stride is not None:
            conv_kwargs_first = deepcopy(conv_kwargs)
            conv_kwargs_first['stride'] = first_stride
        else:
            conv_kwargs_first = conv_kwargs

        super().__init__()
        self.blocks = nn.Sequential(
            *([basic_block(input_feature_channels, output_feature_channels, self.conv_op,
                           conv_kwargs_first, self.norm_op, self.norm_op_kwargs,
                           self.dropout_op, self.dropout_op_kwargs, self.nonlin, self.nonlin_kwargs)] +
              [basic_block(output_feature_channels, output_feature_channels, self.conv_op,
                           conv_kwargs, self.norm_op, self.norm_op_kwargs,
                           self.dropout_op, self.dropout_op_kwargs, self.nonlin, self.nonlin_kwargs)
               for _ in range(num_convs - 1)]))

    def forward(self, x):
        return self.blocks(x)


class Upsample(nn.Module):
    def __init__(self, size=None, scale_factor=None, mode='nearest', align_corners=False):
        super().__init__()
        self.align_corners = align_corners
        self.mode = mode
        self.scale_factor = scale_factor
        self.size = size

    def forward(self, x):
        return F.interpolate(x, size=self.size, scale_factor=self.scale_factor,
                             mode=self.mode, align_corners=self.align_corners)


class Generic_UNet(SegmentationNetwork):
    DEFAULT_BATCH_SIZE_3D = 2
    DEFAULT_PATCH_SIZE_3D = (64, 192, 160)
    SPACING_FACTOR_BETWEEN_STAGES = 2
    BASE_NUM_FEATURES_3D = 30
    MAX_NUMPOOL_3D = 999
    MAX_NUM_FILTERS_3D = 320

    DEFAULT_PATCH_SIZE_2D = (256, 256)
    BASE_NUM_FEATURES_2D = 30
    DEFAULT_BATCH_SIZE_2D = 50
    MAX_NUMPOOL_2D = 999
    MAX_FILTERS_2D = 480

    use_this_for_batch_size_computation_2D = 19739648
    use_this_for_batch_size_computation_3D = 520000000

    def __init__(self, input_channels, base_num_features, num_classes, num_pool,
                 num_conv_per_stage=2, feat_map_mul_on_downscale=2, conv_op=nn.Conv2d,
                 norm_op=nn.BatchNorm2d, norm_op_kwargs=None, dropout_op=nn.Dropout2d,
                 dropout_op_kwargs=None, nonlin=nn.LeakyReLU, nonlin_kwargs=None,
                 deep_supervision=True, dropout_in_localization=False, final_nonlin=softmax_helper,
                 weightInitializer=InitWeights_He(1e-2), pool_op_kernel_sizes=None, conv_kernel_sizes=None,
                 upscale_logits=False, convolutional_pooling=False, convolutional_upsampling=False,
                 max_num_features=None, basic_block=ConvDropoutNormNonlin, seg_output_use_bias=False):
        super().__init__()
        self.convolutional_upsampling = convolutional_upsampling
        self.convolutional_pooling = convolutional_pooling
        self.upscale_logits = upscale_logits
        if nonlin_kwargs is None:
            nonlin_kwargs = {'negative_slope': 1e-2, 'inplace': True}
        if dropout_op_kwargs is None:
            dropout_op_kwargs = {'p': 0.5, 'inplace': True}
        if norm_op_kwargs is None:
            norm_op_kwargs = {'eps': 1e-5, 'affine': True, 'momentum': 0.1}

        self.conv_kwargs = {'stride': 1, 'dilation': 1, 'bias': True}
        self.nonlin = nonlin
        self.nonlin_kwargs = nonlin_kwargs
        self.dropout_op_kwargs = dropout_op_kwargs
        self.norm_op_kwargs = norm_op_kwargs
        self.weightInitializer = weightInitializer
        self.conv_op = conv_op
        self.norm_op = norm_op
        self.dropout_op = dropout_op
        self.num_classes = num_classes
        self.final_nonlin = final_nonlin
        self._deep_supervision = deep_supervision
        self.do_ds = deep_supervision

        if conv_op == nn.Conv2d:
            upsample_mode = 'bilinear'
            pool_op = nn.MaxPool2d
            transpconv = nn.ConvTranspose2d
            if pool_op_kernel_sizes is None:
                pool_op_kernel_sizes = [(2, 2)] * num_pool
            if conv_kernel_sizes is None:
                conv_kernel_sizes = [(3, 3)] * (num_pool + 1)
        elif conv_op == nn.Conv3d:
            upsample_mode = 'trilinear'
            pool_op = nn.MaxPool3d
            transpconv = nn.ConvTranspose3d
            if pool_op_kernel_sizes is None:
                pool_op_kernel_sizes = [(2, 2, 2)] * num_pool
            if conv_kernel_sizes is None:
                conv_kernel_sizes = [(3, 3, 3)] * (num_pool + 1)
        else:
            raise ValueError("unknown convolution dimensionality, conv op: %s" % str(conv_op))

        self.input_shape_must_be_divisible_by = np.prod(pool_op_kernel_sizes, 0, dtype=np.int64)
        self.pool_op_kernel_sizes = pool_op_kernel_sizes
        self.conv_kernel_sizes = conv_kernel_sizes
        self.conv_pad_sizes = [[1 if i == 3 else 0 for i in krnl] for krnl in self.conv_kernel_sizes]

        if max_num_features is None:
            self.max_num_features = self.MAX_NUM_FILTERS_3D if self.conv_op == nn.Conv3d else self.MAX_FILTERS_2D
        else:
            self.max_num_features = max_num_features

        self.conv_blocks_context = []
        self.conv_blocks_localization = []
        self.td, self.tu = [], []
        self.seg_outputs = []

        # encoder
        output_features = base_num_features
        input_features = input_channels
        for d in range(num_pool):
            if d != 0 and self.convolutional_pooling:
                first_stride = pool_op_kernel_sizes[d - 1]
            else:
                first_stride = None
            self.conv_kwargs['kernel_size'] = self.conv_kernel_sizes[d]
            self.conv_kwargs['padding'] = self.conv_pad_sizes[d]

            self.conv_blocks_context.append(
                StackedConvLayers(input_features, output_features, num_conv_per_stage,
                                  self.conv_op, self.conv_kwargs, self.norm_op, self.norm_op_kwargs,
                                  self.dropout_op, self.dropout_op_kwargs,
                                  self.nonlin, self.nonlin_kwargs, first_stride)
            )
            if not self.convolutional_pooling:
                self.td.append(pool_op(pool_op_kernel_sizes[d]))

            input_features = output_features
            output_features = int(np.round(output_features * feat_map_mul_on_downscale))
            output_features = min(output_features, self.max_num_features)

        # bottleneck
        if self.convolutional_pooling:
            first_stride = pool_op_kernel_sizes[-1]
        else:
            first_stride = None

        if self.convolutional_upsampling:
            final_num_features = output_features
        else:
            final_num_features = self.conv_blocks_context[-1].output_channels

        self.conv_kwargs['kernel_size'] = self.conv_kernel_sizes[num_pool]
        self.conv_kwargs['padding'] = self.conv_pad_sizes[num_pool]
        self.conv_blocks_context.append(nn.Sequential(
            StackedConvLayers(input_features, output_features, num_conv_per_stage - 1, self.conv_op, self.conv_kwargs,
                              self.norm_op, self.norm_op_kwargs, self.dropout_op, self.dropout_op_kwargs,
                              self.nonlin, self.nonlin_kwargs, first_stride),
            StackedConvLayers(output_features, final_num_features, 1, self.conv_op, self.conv_kwargs,
                              self.norm_op, self.norm_op_kwargs, self.dropout_op, self.dropout_op_kwargs,
                              self.nonlin, self.nonlin_kwargs)
        ))

        # decoder
        if not dropout_in_localization:
            old_dropout_p = self.dropout_op_kwargs['p']
            self.dropout_op_kwargs['p'] = 0.0

        for u in range(num_pool):
            nfeatures_from_down = final_num_features
            nfeatures_from_skip = self.conv_blocks_context[-(2 + u)].output_channels
            n_features_after_tu_and_concat = nfeatures_from_skip * 2

            if u != num_pool - 1 and not self.convolutional_upsampling:
                final_num_features = self.conv_blocks_context[-(3 + u)].output_channels
            else:
                final_num_features = nfeatures_from_skip

            if not self.convolutional_upsampling:
                self.tu.append(Upsample(scale_factor=pool_op_kernel_sizes[-(u + 1)], mode=upsample_mode))
            else:
                self.tu.append(transpconv(nfeatures_from_down, nfeatures_from_skip,
                                          pool_op_kernel_sizes[-(u + 1)], pool_op_kernel_sizes[-(u + 1)], bias=False))

            self.conv_kwargs['kernel_size'] = self.conv_kernel_sizes[-(u + 1)]
            self.conv_kwargs['padding'] = self.conv_pad_sizes[-(u + 1)]
            self.conv_blocks_localization.append(nn.Sequential(
                StackedConvLayers(n_features_after_tu_and_concat, nfeatures_from_skip, num_conv_per_stage - 1,
                                  self.conv_op, self.conv_kwargs, self.norm_op, self.norm_op_kwargs,
                                  self.dropout_op, self.dropout_op_kwargs, self.nonlin, self.nonlin_kwargs),
                StackedConvLayers(nfeatures_from_skip, final_num_features, 1, self.conv_op, self.conv_kwargs,
                                  self.norm_op, self.norm_op_kwargs, self.dropout_op, self.dropout_op_kwargs,
                                  self.nonlin, self.nonlin_kwargs)
            ))

        for ds in range(len(self.conv_blocks_localization)):
            self.seg_outputs.append(self.conv_op(self.conv_blocks_localization[ds][-1].output_channels, num_classes,
                                                 1, 1, 0, 1, 1, seg_output_use_bias))

        self.upscale_logits_ops = []
        cum_upsample = np.cumprod(np.vstack(pool_op_kernel_sizes), axis=0)[::-1]
        for usl in range(num_pool - 1):
            if self.upscale_logits:
                self.upscale_logits_ops.append(
                    Upsample(scale_factor=tuple([int(i) for i in cum_upsample[usl + 1]]), mode=upsample_mode))
            else:
                self.upscale_logits_ops.append(lambda x: x)

        if not dropout_in_localization:
            self.dropout_op_kwargs['p'] = old_dropout_p

        # register
        self.conv_blocks_localization = nn.ModuleList(self.conv_blocks_localization)
        self.conv_blocks_context = nn.ModuleList(self.conv_blocks_context)
        self.td = nn.ModuleList(self.td)
        self.tu = nn.ModuleList(self.tu)
        self.seg_outputs = nn.ModuleList(self.seg_outputs)
        if self.upscale_logits:
            self.upscale_logits_ops = nn.ModuleList(self.upscale_logits_ops)

        # === SAT 模块（最小侵入：仅在 3D 启用） ===
        self.use_sat = (self.conv_op == nn.Conv3d)
        self.sat_dim = int(os.getenv("NNUNET_SAT_DIM", "64"))
        self.sat_heads_num = int(os.getenv("NNUNET_SAT_NHEAD", "8"))
        self.sat_layers = int(os.getenv("NNUNET_SAT_NLAYERS", "1"))

        # T2S/TVC 开关与路由参数
        self.t2s_enable = bool(int(os.getenv("NNUNET_T2S_ENABLE", "1")))
        self.t2s_rule_strength = float(os.getenv("NNUNET_T2S_RULE", "0.6"))
        self.tvc_enable = bool(int(os.getenv("NNUNET_TVC_ENABLE", "1")))
        # 文本编码器（改为 CLIP 文本塔）

        default_text_model = os.getenv("NNUNET_TEXT_MODEL", "openai/clip-vit-base-patch32")


        if self.use_sat:
            # 文本编码器
            self.sat_text = SATTextEncoder(
                model_name=default_text_model,
                freeze=bool(int(os.getenv("NNUNET_TEXT_FREEZE", "1"))),
                max_len=int(os.getenv("NNUNET_TEXT_MAXLEN", "77")),  # CLIP 常用 77
                proj_dim=self.sat_dim
            )
            # 可选：打印一行确认加载的是 CLIP
            print(f"[SAT] Text model = {getattr(self.sat_text.encoder, 'name_or_path', 'n/a')} "
                  f"({self.sat_text.encoder.__class__.__name__}), proj_dim={self.sat_dim}")

            # 编码器多尺度通道数（包含 bottleneck）
            enc_channels = [blk.output_channels for blk in self.conv_blocks_context[:-1]]
            enc_channels.append(self.conv_blocks_context[-1][-1].output_channels)  # bottleneck
            self.sat_pool = MultiScalePool(enc_channels, d_model=self.sat_dim)
            self.sat_qdec = SATQueryDecoder(d_model=self.sat_dim, nhead=self.sat_heads_num, num_layers=self.sat_layers)

            # 选择 3 个尺度（low/mid/high）
            U = len(self.tu)
            self.u_low = max(0, min(U - 1, int(os.getenv("NNUNET_T2S_LOW", "0"))))
            self.u_mid = max(0, min(U - 1, int(os.getenv("NNUNET_T2S_MID", str(U // 2)))))
            self.u_high = max(0, min(U - 1, int(os.getenv("NNUNET_T2S_HIGH", str(U - 1)))))

            # 路由器与各尺度 head
            self.token_router = TokenToScaleRouter(d_model=self.sat_dim, rule_strength=self.t2s_rule_strength)
            self._loc_out_channels = [blk[-1].output_channels for blk in self.conv_blocks_localization]
            # === 语义 query 生成：cross-attn 版（用 encoder 集成做 K/V，替代 router 的 softmax 加权）===
            self.sem_xattn_enable = bool(int(os.getenv("NNUNET_SEM_XATTN", "0")))
            self.sem_levels = int(os.getenv("NNUNET_SEM_LEVELS", "3"))   # 学习几个 query
            if self.sem_xattn_enable:
                self.sem_xattn = SemQueryXAttn(d_model=self.sat_dim, n_levels=self.sem_levels, nhead=self.sat_heads_num)
                print(f"[SEMX] semantic query via cross-attn over (text + encoder集成), n_levels={self.sem_levels}")
            else:
                self.sem_xattn = None

            # === 逐层 query 注入：第 i 个 query 调制第 i 个解码层 ===
            # NNUNET_QINJECT=1 开启；MODE=cross(真cross-attn,每层attend全部query) 或 film(逐query FiLM)。
            self.qinject_enable = bool(int(os.getenv("NNUNET_QINJECT", "0")))
            self.qinject_mode = os.getenv("NNUNET_QINJECT_MODE", "cross").strip().lower()
            if self.qinject_enable:
                U = len(self.tu)
                _st = os.getenv("NNUNET_QINJECT_STAGES", "0,1,2,3,4")
                self.qinject_stages = sorted({int(s) for s in _st.split(",") if s.strip() != "" and 0 <= int(s) < U})
                if self.qinject_mode == "cross":
                    self.qinject = nn.ModuleDict({
                        str(u): QueryCrossInject(self._loc_out_channels[u], self.sat_dim, self.sat_heads_num)
                        for u in self.qinject_stages})
                    self.qinject_film = None
                else:  # film
                    def _mk_qfilm(c):
                        m = nn.Sequential(nn.Linear(self.sat_dim, self.sat_dim), nn.ReLU(inplace=True),
                                          nn.Linear(self.sat_dim, 2 * c))
                        nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
                        return m
                    self.qinject_film = nn.ModuleDict({str(u): _mk_qfilm(self._loc_out_channels[u]) for u in self.qinject_stages})
                    self.qinject = None
                print(f"[QINJECT] mode={self.qinject_mode}, per-stage query injection on stages {self.qinject_stages} "
                      f"(需 sem_levels≥{len(self.qinject_stages)}, 当前={self.sem_levels})")
            else:
                self.qinject_film = None
                self.qinject = None
                self.qinject_stages = []
            self.sat_heads_map = nn.ModuleDict({
                "low":  SATDotProductHead(dec_feat_c=self._loc_out_channels[self.u_low],  d_model=self.sat_dim),
                "mid":  SATDotProductHead(dec_feat_c=self._loc_out_channels[self.u_mid],  d_model=self.sat_dim),
                "high": SATDotProductHead(dec_feat_c=self._loc_out_channels[self.u_high], d_model=self.sat_dim),
            })

            # === FiLM：用文本 query 调制解码器特征（让文本真正进入分割主干）===
            # NNUNET_FILM=1 开启。每个尺度一个 MLP: query[P] -> (gamma[C], beta[C])
            # 施加 x = (1 + gamma) * x + beta，(1+gamma) 使初始约为恒等变换。
            self.film_enable = bool(int(os.getenv("NNUNET_FILM", "0")))
            if self.film_enable:
                def _make_film(c):
                    return nn.Sequential(
                        nn.Linear(self.sat_dim, self.sat_dim), nn.ReLU(inplace=True),
                        nn.Linear(self.sat_dim, 2 * c),
                    )
                self.film_gen = nn.ModuleDict({
                    "low":  _make_film(self._loc_out_channels[self.u_low]),
                    "mid":  _make_film(self._loc_out_channels[self.u_mid]),
                    "high": _make_film(self._loc_out_channels[self.u_high]),
                })
                # 末层零初始化：训练开始时 gamma=beta=0 → 完全恒等，稳定起步
                for m in self.film_gen.values():
                    nn.init.zeros_(m[-1].weight)
                    nn.init.zeros_(m[-1].bias)
                self._film_u2key = {self.u_low: "low", self.u_mid: "mid", self.u_high: "high"}
                # FiLM 的尺寸门控（match/reverse），与 trainer 侧一致，用文本解析尺寸（推理时也可用）
                self.film_mode = os.getenv("NNUNET_GRAN_MODE", "off").strip().lower()
                self.film_thr_cm = float(os.getenv("NNUNET_FILM_THR_CM", "4.38"))
                self._film_size_re = re.compile(
                    r'(?:tumor\s*size|max\s*diameter|size)[:\s]*([0-9]+(?:\.[0-9]+)?)\s*cm', re.IGNORECASE)
                print(f"[FiLM] enabled on scales u_low={self.u_low}, u_mid={self.u_mid}, "
                      f"u_high={self.u_high}; mode={self.film_mode}, thr={self.film_thr_cm}cm")
            else:
                self.film_gen = None

            # === Cross-Attention 融合：解码器特征(Q) 交叉注意 CLIP 文本 token(K/V) ===
            # NNUNET_XATTN=1 开启。NNUNET_XATTN_STAGES 指定解码层(默认全部层)；把文本按空间位置注入主干。
            self.xattn_enable = bool(int(os.getenv("NNUNET_XATTN", "0")))
            if self.xattn_enable:
                U = len(self.tu)
                _st = os.getenv("NNUNET_XATTN_STAGES", ",".join(str(i) for i in range(U)))  # 默认全部解码层
                self.xattn_stages = sorted({int(s) for s in _st.split(",") if s.strip() != "" and 0 <= int(s) < U})
                self.xattn = nn.ModuleDict({
                    str(u): CrossAttnFuse(self._loc_out_channels[u], self.sat_dim, self.sat_heads_num)
                    for u in self.xattn_stages
                })
                print(f"[XATTN] cross-attn fusion on decoder stages {self.xattn_stages} "
                      f"(共{U}层); nhead={self.sat_heads_num}")
            else:
                self.xattn = None
                self.xattn_stages = []

            # === Scale-Conditioned Text（尺度条件化文本，双向）===
            # NNUNET_SCT=1 开启。NNUNET_SCT_STAGES 指定注入的解码层(默认 0/1/2)。
            # NNUNET_SCT_SRC=decoder(默认) | encoder：分支A 的 K/V 用 decoder 还是对应尺度的 encoder skip。
            self.sct_enable = bool(int(os.getenv("NNUNET_SCT", "0")))
            self.sct_src = os.getenv("NNUNET_SCT_SRC", "decoder").strip().lower()
            # === 融合方式：xattn(默认,双向cross-attn) | dotcat(VoxTell式点积图concat)
            #     | qcat(语义query broadcast-concat) | qcat_dec(query 由本层decoder特征现算)
            #     | qcat_sct(分支A复用SCT，分支B改broadcast-concat；与 xattn 严格嵌套)
            #     | concat(文本均值broadcast-concat) | concat_replace(直接替换) ===
            self.sct_mode = os.getenv("NNUNET_SCT_MODE", "xattn").strip().lower()
            if self.sct_mode not in ("xattn", "concat", "concat_replace",
                                     "dotcat", "dotcat_perlevel",
                                     "qcat", "qcat_perlevel", "qcat_dec",
                                     "qcat_sct", "qcat_sct_cos"):
                print(f"[SCT] Warning: 未知 NNUNET_SCT_MODE={self.sct_mode}，回退 xattn")
                self.sct_mode = "xattn"
            self.sct_qdec = None
            self.sct_qdec_kv = "dec"
            if self.sct_enable:
                U = len(self.tu)
                _st = os.getenv("NNUNET_SCT_STAGES", f"{self.u_low},{self.u_mid},{self.u_high}")
                self.sct_stages = sorted({int(s) for s in _st.split(",") if s.strip() != "" and 0 <= int(s) < U})
                _concat = self.sct_mode in ("concat", "concat_replace")
                _dotcat = self.sct_mode in ("dotcat", "dotcat_perlevel")
                _qcat = self.sct_mode in ("qcat", "qcat_perlevel", "qcat_dec")
                _qdec = self.sct_mode == "qcat_dec"
                _qsct = self.sct_mode in ("qcat_sct", "qcat_sct_cos")
                _qcos = self.sct_mode == "qcat_sct_cos"
                _perlevel = self.sct_mode in ("dotcat_perlevel", "qcat_perlevel")
                # concat/dotcat/qcat 没有分支A(文本attend视觉)，用不到 encoder K/V
                if (_concat or _dotcat or _qcat) and self.sct_src == "encoder":
                    print(f"[SCT] Warning: NNUNET_SCT_SRC=encoder 在 {self.sct_mode} 模式下无意义，已忽略")
                    self.sct_src = "decoder"
                # decoder 层 u 对应的 encoder skip = skips[-(u+1)] = skips[U-1-u]，通道 enc_channels[U-1-u]
                def _enc_feat_c(u):
                    if self.sct_src != "encoder":
                        return None
                    idx = U - 1 - u
                    return enc_channels[idx] if 0 <= idx < len(enc_channels) else None
                if _qsct:
                    # 分支A 照抄 SCT（保留 token→voxel 注意力，DVC_ANCHOR=sct 可用），
                    # 分支B 换成 broadcast-concat；与 xattn 只差分支B，严格嵌套对照
                    _unorm = bool(int(os.getenv("NNUNET_SCT_CONCAT_NORM", "0")))
                    _qmode = "replace" if os.getenv("NNUNET_SCT_QCAT_REPLACE", "0") == "1" else "residual"
                    _cdir = os.getenv("NNUNET_SCT_COS_DIR", "pix2sem").strip().lower()
                    if _cdir not in ("pix2sem", "sem2pix"):
                        raise ValueError(f"NNUNET_SCT_COS_DIR 只能是 pix2sem / sem2pix，收到 {_cdir}")
                    self.sct = nn.ModuleDict({
                        str(u): ScaleCondTextQCat(self._loc_out_channels[u], self.sat_dim,
                                                  nhead=self.sat_heads_num,
                                                  enc_feat_c=_enc_feat_c(u),
                                                  use_norm=_unorm, mode=_qmode,
                                                  use_cos=_qcos, cos_dir=_cdir)
                        for u in self.sct_stages
                    })
                    print(f"[SCT] SCT分支A + query broadcast-concat"
                          f"{' + 逐voxel余弦图(' + _cdir + ')' if _qcos else ''} on decoder stages "
                          f"{self.sct_stages} (共{U}层); nhead={self.sat_heads_num}; "
                          f"src={self.sct_src}; mode={_qmode}; InstanceNorm={_unorm}")
                    if _unorm:
                        print("[SCT] ⚠ WARNING: NNUNET_SCT_CONCAT_NORM=1 时语义项为空间常数，"
                              "会被 InstanceNorm 精确抵消，文本贡献恒等于 0（实测 ~1.9e-06）。"
                              "本次运行等价于 text-free baseline，请勿据此下消融结论。")
                elif _qcat:
                    # 语义 query broadcast 到该层空间尺寸 → 与视觉 concat → 1x1 conv 投回 C
                    _G = 1 if _qdec else (self.sem_levels if self.sem_xattn_enable else 3)
                    # ⚠ InstanceNorm 会精确消掉空间常数的语义项，默认关掉；设 1 仅为复现参考实现
                    _unorm = bool(int(os.getenv("NNUNET_SCT_CONCAT_NORM", "0")))
                    _qmode = "replace" if os.getenv("NNUNET_SCT_QCAT_REPLACE", "0") == "1" else "residual"
                    _lvl = {u: i for i, u in enumerate(self.sct_stages)} if _perlevel else {}
                    if _perlevel and _G < len(self.sct_stages):
                        print(f"[SCT] Warning: qcat_perlevel 需要 G>=注入层数，当前 G={_G} < "
                              f"{len(self.sct_stages)}，越界的层会复用第 {_G - 1} 个语义向量")
                    self.sct = nn.ModuleDict({
                        str(u): ScaleCondQueryConcat(self._loc_out_channels[u], self.sat_dim,
                                                     n_levels=_G,
                                                     level_idx=_lvl.get(u) if _perlevel else None,
                                                     use_norm=_unorm, mode=_qmode,
                                                     dec_query=_qdec)
                        for u in self.sct_stages
                    })
                    if _qdec:
                        # 全网共享一份：逐层独占会把梯度路径切太细（见 dotcat_perlevel 的教训）
                        self.sct_qdec = DecQueryXAttn(self.sat_dim, nhead=self.sat_heads_num)
                        self.sct_qdec_kv = os.getenv("NNUNET_SCT_QDEC_KV", "dec").strip().lower()
                        if self.sct_qdec_kv not in ("dec", "decenc"):
                            print(f"[SCT] Warning: 未知 NNUNET_SCT_QDEC_KV={self.sct_qdec_kv}，回退 dec")
                            self.sct_qdec_kv = "dec"
                        _which = ("每层用本层 decoder 特征现算 query"
                                  f"(K/V=文本{'+encoder多尺度' if self.sct_qdec_kv == 'decenc' else ''}+本层decoder)")
                    else:
                        _which = "第i层只用第i个语义向量" if _perlevel else f"每层用{_G}个语义向量的均值"
                    print(f"[SCT] query broadcast-concat on decoder stages {self.sct_stages} "
                          f"(共{U}层); G={_G}; {_which}; mode={_qmode}; InstanceNorm={_unorm}")
                    if _unorm:
                        print("[SCT] ⚠ WARNING: NNUNET_SCT_CONCAT_NORM=1 时语义项为空间常数，"
                              "会被 InstanceNorm 精确抵消，文本贡献恒等于 0（实测 ~1.9e-06）。"
                              "本次运行等价于 text-free baseline，请勿据此下消融结论。")
                elif _dotcat:
                    # G = 语义向量个数：sem_xattn 开时 = SEM_LEVELS，否则用 router 的 3 档
                    _G = self.sem_levels if self.sem_xattn_enable else 3
                    _dscale = bool(int(os.getenv("NNUNET_SCT_DOT_SCALE", "0")))
                    # perlevel：按注入层在 sct_stages 里的位次分配语义向量(与 qinject 同约定)
                    _lvl = {u: i for i, u in enumerate(self.sct_stages)} if _perlevel else {}
                    if _perlevel and _G < len(self.sct_stages):
                        print(f"[SCT] Warning: perlevel 需要 G>=注入层数，当前 G={_G} < "
                              f"{len(self.sct_stages)}，越界的层会复用第 {_G - 1} 个语义向量")
                    self.sct = nn.ModuleDict({
                        str(u): ScaleCondTextDot(self._loc_out_channels[u], self.sat_dim,
                                                 n_levels=_G, dot_scale=_dscale,
                                                 level_idx=_lvl.get(u) if _perlevel else None)
                        for u in self.sct_stages
                    })
                    if _perlevel:
                        print(f"[SCT] VoxTell-style dot-product concat (per-level) on decoder stages "
                              f"{self.sct_stages} (共{U}层); G={_G}; 第i层只用第i个语义向量; "
                              f"dot_scale={_dscale}")
                    else:
                        print(f"[SCT] VoxTell-style dot-product concat on decoder stages {self.sct_stages} "
                              f"(共{U}层); G={_G}; 每层用全部{_G}个语义向量; dot_scale={_dscale}")
                elif _concat:
                    _affine = bool(int(os.getenv("NNUNET_SCT_CONCAT_AFFINE", "1")))
                    _unorm = bool(int(os.getenv("NNUNET_SCT_CONCAT_NORM", "0")))
                    _cmode = "replace" if self.sct_mode == "concat_replace" else "residual"
                    self.sct = nn.ModuleDict({
                        str(u): ScaleCondTextConcat(self._loc_out_channels[u], self.sat_dim, self.sat_heads_num,
                                                    enc_feat_c=None, mode=_cmode, affine_norm=_affine,
                                                    use_norm=_unorm)
                        for u in self.sct_stages
                    })
                    print(f"[SCT] broadcast-concat injection on decoder stages {self.sct_stages} "
                          f"(共{U}层); mode={_cmode}; InstanceNorm={_unorm}; affine_norm={_affine}")
                    if _unorm:
                        print("[SCT] ⚠ WARNING: NNUNET_SCT_CONCAT_NORM=1 时语义项为空间常数，"
                              "会被 InstanceNorm 精确抵消，文本贡献恒等于 0（实测 ~1.9e-06）。"
                              "本次运行等价于 text-free baseline，请勿据此下消融结论。")
                else:
                    self.sct = nn.ModuleDict({
                        str(u): ScaleCondText(self._loc_out_channels[u], self.sat_dim, self.sat_heads_num,
                                              enc_feat_c=_enc_feat_c(u))
                        for u in self.sct_stages
                    })
                    print(f"[SCT] cross-attn injection on decoder stages {self.sct_stages} "
                          f"(共{U}层); nhead={self.sat_heads_num}; src={self.sct_src}")
            else:
                self.sct = None
                self.sct_stages = []

            # === DVC 锚点来源：alpha(默认,router权重) | sct(用SCT分支A的token→voxel注意力选锚) ===
            self.dvc_anchor = os.getenv("NNUNET_DVC_ANCHOR", "alpha").strip().lower()
            # concat 融合没有分支A，产不出 token→voxel 注意力图，sct 锚点不可用
            # （qcat_sct 保留了分支A，所以它和 xattn 一样可用）
            if self.dvc_anchor == "sct" and getattr(self, "sct_mode", "xattn") not in ("xattn", "qcat_sct", "qcat_sct_cos"):
                print("[SCT] Warning: concat 模式无 token→voxel 注意力，NNUNET_DVC_ANCHOR=sct 回退 alpha")
                self.dvc_anchor = "alpha"

            # === DVC 全层：为指定解码层建独立投影头(仅供 DVC 取 pixP)，突破 low/mid/high 三层限制 ===
            # NNUNET_DVC_STAGES="0,1,2,3,4,5" 开启全层；默认空=沿用经典 3 层路径，行为不变。
            _dst = os.getenv("NNUNET_DVC_STAGES", "").strip()
            if _dst:
                U = len(self.tu)
                self.dvc_stages = sorted({int(s) for s in _dst.split(",")
                                          if s.strip() != "" and 0 <= int(s) < U})
                self.dvc_heads = nn.ModuleDict({
                    str(u): SATDotProductHead(dec_feat_c=self._loc_out_channels[u], d_model=self.sat_dim)
                    for u in self.dvc_stages
                })
                print(f"[DVC] dedicated projection heads on decoder stages {self.dvc_stages}")
            else:
                self.dvc_stages = []
                self.dvc_heads = None

        if self.weightInitializer is not None:
            self.apply(self.weightInitializer)

    def _film_focus_keys(self, texts):
        """
        为每个样本决定 FiLM 施加的尺度 key（'low'/'mid'/'high' 或 None）。
        由文本解析病灶尺寸：大(>=thr)→粗尺度, 小(<thr)→细尺度；match/reverse 决定方向。
        解析不到尺寸的样本返回 None（不调制，中性）。
        """
        focus = []
        for t in texts:
            m = self._film_size_re.search(t or "")
            if not m:
                focus.append(None); continue
            cm = float(m.group(1))
            big = cm >= self.film_thr_cm
            if self.film_mode == "match":
                focus.append("low" if big else "high")
            elif self.film_mode == "reverse":
                focus.append("high" if big else "low")
            else:
                focus.append(None)   # off/uniform: FiLM 不做尺寸门控
        return focus

    def _apply_film(self, x, key, q, focus_keys):
        """在尺度 key 上，用 query q 生成 (gamma,beta) 调制 x；仅对 focus==key 的样本施加。"""
        B = x.shape[0]
        gb = self.film_gen[key](q.reshape(B, -1))          # [B, 2C]
        C = gb.shape[1] // 2
        gamma, beta = gb[:, :C], gb[:, C:]                 # [B,C]
        shape = (B, C) + (1,) * (x.dim() - 2)
        modulated = (1.0 + gamma.view(shape)) * x + beta.view(shape)
        # 逐样本门控：focus==key 的样本用调制结果，其余保持原样
        sel = x.new_zeros((B,) + (1,) * (x.dim() - 1))
        for b in range(B):
            if focus_keys is not None and focus_keys[b] == key:
                sel[b] = 1.0
        return sel * modulated + (1.0 - sel) * x

    def forward(self, x, texts: Optional[List[str]] = None):

        skips = []
        seg_outputs = []
        enc_feats_for_sat = []

        # encoder
        for d in range(len(self.conv_blocks_context) - 1):
            x = self.conv_blocks_context[d](x)
            skips.append(x)
            enc_feats_for_sat.append(x)
            if not self.convolutional_pooling:
                x = self.td[d](x)

        # bottleneck
        x = self.conv_blocks_context[-1](x)
        enc_feats_for_sat.append(x)

        # === SAT 查询构造（稳健版本） ===
        have_text = (self.use_sat and (texts is not None) and self.t2s_enable)
        q_low = q_mid = q_high = None
        tokens_norm = alpha_high = None
        kv = None
        sem_q = None
        if have_text:
            # 1) 文本编码：tok=[B,L,P]；q_init=[B,P] 作为兜底
            tok, q_init = self.sat_text(texts)

            # 2) K/V
            kv = self.sat_pool(enc_feats_for_sat)  # [B,S,P]

            # 3) 语义 query 生成（router-softmax 或 cross-attn 版）
            route = self.token_router(tok, texts)
            tokens_norm = route["tokens_norm"]    # [B,L,P] (TVC 需要)
            alpha_all   = route["alpha"]          # [B,L,3]
            alpha_high  = alpha_all[:, :, 2]      # [B,L] (for TVC)
            if self.sem_xattn is not None:
                # 用 cross-attn 生成语义 query：query 去注意「文本 token + encoder 集成(kv)」
                q_by_cat = self.sem_xattn(tok, kv)   # [B,N,P]
            else:
                q_by_cat = route["q_by_cat"]         # [B,3,P] router softmax 加权
            sem_q = q_by_cat                         # [B,N,P] 供逐层 query 注入使用

            # 4) 兜底，保证每一类非空
            def _ensure_nonzero(q_cat, q_init_vec, eps=1e-8):
                q_cat = torch.nan_to_num(q_cat, nan=0.0, posinf=0.0, neginf=0.0)
                bad = (q_cat.norm(dim=-1) < eps).squeeze(1)   # [B]
                if bad.any():
                    q_cat = q_cat.clone()
                    q_cat[bad] = q_init_vec[bad].unsqueeze(1)
                return q_cat

            q0 = _ensure_nonzero(q_by_cat[:, 0:1, :], q_init)  # low
            q1 = _ensure_nonzero(q_by_cat[:, 1:2, :], q_init)  # mid
            q2 = _ensure_nonzero(q_by_cat[:, 2:3, :], q_init)  # high

            q0 = F.normalize(q0, dim=-1, eps=1e-8).to(kv.device)
            q1 = F.normalize(q1, dim=-1, eps=1e-8).to(kv.device)
            q2 = F.normalize(q2, dim=-1, eps=1e-8).to(kv.device)

            # 5) 解码得到最终 query
            q_low  = self.sat_qdec(q0, kv)   # [B,1,P]
            q_mid  = self.sat_qdec(q1, kv)   # [B,1,P]
            q_high = self.sat_qdec(q2, kv)   # [B,1,P]
        # === /SAT ===

        # decoder
        aux_logits = {}
        tvc_cache = None
        # FiLM: 逐样本决定各自施加的尺度（基于文本尺寸 + match/reverse）
        film_on = have_text and (self.film_gen is not None)
        film_focus = self._film_focus_keys(texts) if film_on else None
        xattn_on = have_text and (self.xattn is not None) and (tok is not None)
        sct_on = have_text and (self.sct is not None) and (tok is not None)
        qinject_on = have_text and (sem_q is not None) and ((self.qinject is not None) or (self.qinject_film is not None))
        for u in range(len(self.tu)):
            x = self.tu[u](x)
            x = torch.cat((x, skips[-(u + 1)]), dim=1)
            x = self.conv_blocks_localization[u](x)

            # === 逐层 query 注入：第 i 个 query → 第 i 个解码层 ===
            if qinject_on and (u in self.qinject_stages):
                i = self.qinject_stages.index(u)
                if i < sem_q.shape[1]:
                    if self.qinject is not None:            # cross-attn 注入(每层attend全部query)
                        x = self.qinject[str(u)](x, sem_q)
                    else:                                    # FiLM 注入(逐query)
                        qi = sem_q[:, i]                     # [B,P]
                        gb = self.qinject_film[str(u)](qi)   # [B,2C]
                        C = gb.shape[1] // 2
                        gamma, beta = gb[:, :C], gb[:, C:]
                        shp = (x.shape[0], C) + (1,) * (x.dim() - 2)
                        x = (1.0 + gamma.view(shp)) * x + beta.view(shp)

            # === Scale-Conditioned Text：文本随尺度自适应，再回注调制（可配层）===
            if sct_on and (str(u) in self.sct):
                _dvc_layer = (self.dvc_heads is not None and str(u) in self.dvc_heads)
                _want_attn = (getattr(self, "dvc_anchor", "alpha") == "sct"
                              and self.tvc_enable
                              and (u in (self.u_low, self.u_mid, self.u_high) or _dvc_layer))
                # encoder 模式：分支A 用该 decoder 层对应的 encoder skip 特征作 K/V
                _enc_feat = skips[-(u + 1)] if getattr(self, "sct_src", "decoder") == "encoder" else None
                _kw = {"enc_feat": _enc_feat}
                # dotcat：语义向量当 G 个"类别原型"与视觉逐 voxel 点积，需额外传 sem_q
                # qcat  ：语义向量 broadcast 到空间尺寸后与视觉 concat，同样需要 sem_q
                # (perlevel 也走这里，取哪个向量由模块内的 level_idx 决定)
                _m = getattr(self, "sct_mode", "xattn")
                if _m in ("dotcat", "dotcat_perlevel", "qcat", "qcat_perlevel"):
                    _kw["sem_q"] = sem_q
                elif _m == "qcat_dec" and self.sct_qdec is not None:
                    # 真 scale-conditioned：用本层 decoder 特征现算语义向量 [B,1,P]
                    _dkv = self.sct[str(u)].dec_pool(x)
                    if self.sct_qdec_kv == "decenc" and kv is not None:
                        _dkv = torch.cat([kv, _dkv], dim=1)
                    _kw["sem_q"] = self.sct_qdec(tok, _dkv)
                if _want_attn:
                    x, _sct_attn_u = self.sct[str(u)](x, tok, return_attn=True, **_kw)
                else:
                    x, _sct_attn_u = self.sct[str(u)](x, tok, **_kw), None
                # concat 融合不产注意力图，_sct_attn_u 为 None 时跳过缓存
                if _sct_attn_u is not None:
                    if tvc_cache is None:
                        tvc_cache = {}
                    # 按 DVC 尺度名缓存 SCT 分支A注意力(token→voxel)[B,L,N]；detach 只当选择信号
                    _sa = _sct_attn_u.detach()
                    if u == self.u_high:
                        tvc_cache["sct_attn_high"] = _sa
                    elif u == self.u_mid:
                        tvc_cache["sct_attn_mid"] = _sa
                    elif u == self.u_low:
                        tvc_cache["sct_attn_low"] = _sa
                    if _dvc_layer:
                        tvc_cache[f"sct_attn_layer_{u}"] = _sa

            # === Cross-Attention：文本 token 按空间位置注入解码器特征（可覆盖全部层）===
            if xattn_on and (str(u) in self.xattn):
                x = self.xattn[str(u)](x, tok)

            # === FiLM：文本调制解码器特征（在 seg 输出之前，真正影响分割）===
            if film_on:
                if u == self.u_low and q_low is not None:
                    x = self._apply_film(x, "low", q_low, film_focus)
                if u == self.u_mid and q_mid is not None:
                    x = self._apply_film(x, "mid", q_mid, film_focus)
                if u == self.u_high and q_high is not None:
                    x = self._apply_film(x, "high", q_high, film_focus)

            # 注入 SAT heads
            if have_text:
                if u == self.u_low and q_low is not None:
                    aux_logits["low"] = self.sat_heads_map["low"](x, q_low)
                    # === multi-scale TVC: cache low-scale features ===
                    if self.tvc_enable and bool(int(os.getenv("NNUNET_TVC_MULTISCALE", "0"))):
                        if tvc_cache is None:
                            tvc_cache = {"tokens_norm": tokens_norm, "alpha_high": alpha_high}
                        tvc_cache["pixP_low"] = self.sat_heads_map["low"].project_and_norm(x)
                        tvc_cache["alpha_low"] = alpha_all[:, :, 0] if alpha_all is not None else alpha_high
                if u == self.u_mid and q_mid is not None:
                    aux_logits["mid"] = self.sat_heads_map["mid"](x, q_mid)
                    # === multi-scale TVC: cache mid-scale features ===
                    if self.tvc_enable and bool(int(os.getenv("NNUNET_TVC_MULTISCALE", "0"))):
                        if tvc_cache is None:
                            tvc_cache = {"tokens_norm": tokens_norm, "alpha_high": alpha_high}
                        tvc_cache["pixP_mid"] = self.sat_heads_map["mid"].project_and_norm(x)
                        tvc_cache["alpha_mid"] = alpha_all[:, :, 1] if alpha_all is not None else alpha_high
                if u == self.u_high and q_high is not None:
                    aux_logits["high"] = self.sat_heads_map["high"](x, q_high)
                    if self.tvc_enable:
                        pixP = self.sat_heads_map["high"].project_and_norm(x)
                        if tvc_cache is None:
                            tvc_cache = {}
                        tvc_cache.update({"pixP": pixP, "tokens_norm": tokens_norm, "alpha_high": alpha_high})

                # === DVC 全层：为 dvc_stages 中的层缓存独立投影 pixP(+可选SCT注意力) ===
                if self.tvc_enable and self.dvc_heads is not None and (str(u) in self.dvc_heads):
                    if tvc_cache is None:
                        tvc_cache = {"tokens_norm": tokens_norm, "alpha_high": alpha_high}
                    tvc_cache.setdefault("tokens_norm", tokens_norm)
                    tvc_cache.setdefault("alpha_high", alpha_high)
                    tvc_cache[f"dvc_pixP_{u}"] = self.dvc_heads[str(u)].project_and_norm(x)
                    # 该层若有对应 SCT 注意力(sct 锚点模式)已在上面按 skey 缓存；这里额外按层号存 alpha
                    if alpha_all is not None:
                        # 用 high 档 alpha 作为兜底(全层没有逐层 alpha)
                        tvc_cache[f"dvc_alpha_{u}"] = alpha_high

            seg_outputs.append(self.final_nonlin(self.seg_outputs[u](x)))

        if self._deep_supervision and self.do_ds:
            out_tuple = tuple([seg_outputs[-1]] + [i(j) for i, j in
                                                   zip(list(self.upscale_logits_ops)[::-1], seg_outputs[:-1][::-1])])
        else:
            out_tuple = seg_outputs[-1]

        # 返回 (seg, aux) 以供 Trainer 读取 SAT/TVC（保持向后兼容）
        if have_text and (len(aux_logits) > 0 or tvc_cache is not None):
            aux = {"sat_logits": aux_logits if len(aux_logits) > 0 else None,
                   "tvc_cache": tvc_cache}
            return (out_tuple, aux)
        else:
            return out_tuple

    @staticmethod
    def compute_approx_vram_consumption(patch_size,
                                        num_pool_per_axis,
                                        base_num_features,
                                        max_num_features,
                                        num_modalities,
                                        num_classes,
                                        pool_op_kernel_sizes,
                                        deep_supervision=False,
                                        conv_per_stage=2):
        """
        nnU-Net 原版的显存估计函数
        """
        if not isinstance(num_pool_per_axis, np.ndarray):
            num_pool_per_axis = np.array(num_pool_per_axis)

        npool = len(pool_op_kernel_sizes)

        map_size = np.array(patch_size)
        tmp = np.int64(
            (conv_per_stage * 2 + 1) * np.prod(map_size, dtype=np.int64) * base_num_features
            + num_modalities * np.prod(map_size, dtype=np.int64)
            + num_classes * np.prod(map_size, dtype=np.int64)
        )

        num_feat = base_num_features

        for p in range(npool):
            for pi in range(len(num_pool_per_axis)):
                map_size[pi] /= pool_op_kernel_sizes[p][pi]
            num_feat = min(num_feat * 2, max_num_features)
            num_blocks = (conv_per_stage * 2 + 1) if p < (npool - 1) else conv_per_stage
            tmp += num_blocks * np.prod(map_size, dtype=np.int64) * num_feat
            if deep_supervision and p < (npool - 2):
                tmp += np.prod(map_size, dtype=np.int64) * num_classes

        return tmp
