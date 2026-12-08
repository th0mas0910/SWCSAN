# -*- coding: utf-8 -*-
"""dataset_PU_v8.py
Paderborn University Dataset Loader (v8) - Single-Scale SWT + Physical Features

核心功能:
1. 单尺度 SWT 分解 (Level 4) - 8通道小波系数
2. 物理故障特征 (7维统计特征) - LogRMS, Kurtosis, Crest Factor等
3. 支持多种预处理方式 (SWT/Raw/DWT/VMD) - 用于消融实验

更新日志 (相对 v7):
- 简化为单尺度SWT，删除多尺度融合代码
- 物理特征扩展到7维
"""

from __future__ import annotations
import os
import numpy as np
import torch
from torch.utils.data import Dataset
import pywt
from vmdpy import VMD
from typing import Tuple, Dict

# ==========================================
# 🏷️ 标签配置 (与 v7 完全兼容)
# ==========================================
LABEL_CONFIGS = {
    "artificial": {
        "K001": 0,
        "KA01": 1, "KA03": 2, "KA05": 3, "KA06": 4, "KA07": 5, "KA08": 6, "KA09": 7,
        "KI01": 8, "KI03": 9, "KI05": 10, "KI07": 11, "KI08": 12
    },
    "real": {
        "KA15": 0, "KA16": 1, "KA22": 2, "KA30": 3,
        "KI04": 4, "KI14": 5, "KI16": 6, "KI17": 7, "KI18": 8, "KI21": 9,
        "KB23": 10, "KB24": 11, "KB27": 12
    }
}


def get_filename(condition: str, code: str):
    return f"{condition}_{code}.npz"


def apply_swt_stack(x_1d, level=4, wavelet='db4'):
    """单一尺度 SWT 特征提取 (兼容 v7) """
    x = np.asarray(x_1d, dtype=np.float32).reshape(-1)
    need = 2 ** level
    if len(x) % need != 0:
        pad_len = need - (len(x) % need)
        x = np.pad(x, (0, pad_len), 'edge')
    coeffs = pywt.swt(x, wavelet, level=level)
    feats = []
    for cA, cD in coeffs:
        feats.append(cA.astype(np.float32))
        feats.append(cD.astype(np.float32))
    return np.stack(feats, axis=0)


def apply_dwt_stack(x_1d, level=4, wavelet='db4'):
    """单尺度 DWT 特征提取 (用于消融实验对比)"""
    x = np.asarray(x_1d, dtype=np.float32).reshape(-1)
    need = 2 ** level
    if len(x) % need != 0:
        pad_len = need - (len(x) % need)
        x = np.pad(x, (0, pad_len), 'edge')

    target_len = len(x)
    coeffs = pywt.wavedec(x, wavelet, level=level)
    cA = coeffs[0]
    cD = coeffs[1]

    # 插值到原始长度
    cA_interp = np.interp(np.linspace(0, 1, target_len), np.linspace(0, 1, len(cA)), cA).astype(np.float32)
    cD_interp = np.interp(np.linspace(0, 1, target_len), np.linspace(0, 1, len(cD)), cD).astype(np.float32)

    return np.stack([cA_interp, cD_interp], axis=0)




def apply_vmd_features(x_1d, K=8, alpha=2000, tau=0, DC=0, init=1, tol=1e-6):
    """
    变分模态分解 (VMD) 对照组
    输出 K 个模态 (Modes/BIMFs)，直接作为 K 个通道。
    """
    x = np.asarray(x_1d, dtype=np.float32).reshape(-1)
    u, u_hat, omega = VMD(x, alpha, tau, K, DC, init, tol)
    return u.astype(np.float32) # [K, L]


def compute_fault_features(sig_raw):
    """
    计算7个无量纲故障敏感时域特征

    返回:
        [LogRMS, LogKurtosis, LogCrestFactor,
         LogSkewness, LogImpulseFactor, LogClearanceFactor, LogShapeFactor] - 7 维向量

    特征解释:
    - LogRMS: 能量指标 (B->A 跨域适应关键)
    - LogKurtosis: 峭度 (冲击信号敏感)
    - LogCrestFactor: 波峰因子 (冲击尖锐程度)
    - LogSkewness: 偏度 (振动分布不对称性)
    - LogImpulseFactor: 脉冲因子 = peak/mean(|x|)
    - LogClearanceFactor: 裕度因子 = peak/(mean(sqrt(|x|)))^2
    - LogShapeFactor: 波形因子 = RMS/mean(|x|)
    """
    eps = 1e-9

    # 1. LogRMS (能量)
    rms = np.sqrt(np.mean(sig_raw ** 2))
    log_rms = np.log10(rms + eps)

    # 2. Kurtosis (峭度) - 冲击敏感
    mean_val = np.mean(sig_raw)
    std_val = np.std(sig_raw) + eps
    sig_centered = sig_raw - mean_val
    kurtosis = np.mean(sig_centered ** 4) / (std_val ** 4)
    log_kurtosis = np.log10(kurtosis + eps)

    # 3. Crest Factor (波峰因子) - 冲击尖锐程度
    peak = np.max(np.abs(sig_raw))
    crest_factor = peak / (rms + eps)
    log_crest = np.log10(crest_factor + eps)

    # 4. Skewness (偏度)
    skewness = np.mean(sig_centered ** 3) / (std_val ** 3)
    log_skewness = np.log10(np.abs(skewness) + eps)

    # 5. Impulse Factor (脉冲因子)
    mean_abs = np.mean(np.abs(sig_raw)) + eps
    impulse_factor = peak / mean_abs
    log_impulse = np.log10(impulse_factor + eps)

    # 6. Clearance Factor (裕度因子)
    mean_sqrt_abs = np.mean(np.sqrt(np.abs(sig_raw))) + eps
    clearance_factor = peak / (mean_sqrt_abs ** 2)
    log_clearance = np.log10(clearance_factor + eps)

    # 7. Shape Factor (波形因子)
    shape_factor = rms / mean_abs
    log_shape = np.log10(shape_factor + eps)

    return np.array([log_rms, log_kurtosis, log_crest,
                     log_skewness, log_impulse, log_clearance, log_shape],
                    dtype=np.float32)


class PUDatasetDenseV8(Dataset):
    """
    增强版数据加载器 (v8)

    新增功能:
    - 单尺度 SWT (Level 4, 8通道)
    - 7维物理故障特征向量
    """

    def __init__(
            self,
            root: str,
            condition: str,  # "A", "B", "C", "D"
            task: str = "artificial",
            mode: str = "train_da",  # "train_da" (高重叠) 或 "test_inductive" (零重叠)
            swt_levels: Tuple[int, ...] = (4,),  # 单尺度 SWT
            use_multi_scale: bool = False,  # 已废弃，保留兼容性
            preprocess_type: str = 'swt', # ['swt', 'raw', 'dwt', 'vmd'] 预处理消融分支
            split_ratio: float = 0.8,
            stride: int = 400,
            seed: int = 2025,
            max_samples_per_class: int = 0,  # 0 = 不限制；>0 = 每类最多取前N个样本
    ):
        super().__init__()
        self.root = root
        self.condition = condition
        self.task = task
        self.mode = mode
        self.swt_levels = swt_levels
        self.use_multi_scale = use_multi_scale
        self.preprocess_type = preprocess_type
        self.split_ratio = split_ratio
        self.max_samples_per_class = max_samples_per_class

        # 计算通道数
        if self.preprocess_type == 'raw':
            self.num_channels = 1  # 原始 1D 时序
        elif self.preprocess_type == 'vmd':
            self.num_channels = 8  # VMD 默认 K=8
        elif self.preprocess_type == 'swt':
            # 单尺度 SWT: level * 2 (每层产生 cA 和 cD)
            self.num_channels = max(swt_levels) * 2
        else:  # dwt
            self.num_channels = 2  # DWT 单尺度: cA + cD

        # 1. 自动窗口策略
        if self.condition == "A":
            self.win = 4288
        else:
            self.win = 2560

        # 2. 步长策略
        if self.mode == "test_inductive":
            self.calc_stride = self.win
            print(f"[{condition}-{mode}] Strict Non-overlapping: Stride={self.calc_stride}")
        else:
            self.calc_stride = stride
            print(f"[{condition}-{mode}] Dense Overlapping: Stride={self.calc_stride}")

        if self.task not in LABEL_CONFIGS:
            raise ValueError(f"Unknown task. Options: {list(LABEL_CONFIGS.keys())}")
        self.label_map = LABEL_CONFIGS[self.task]
        self.target_codes = list(self.label_map.keys())

        self._segments = []
        self._win_index = []
        self._load_and_split()

        print(f"   [V8] SWT Level: {self.swt_levels[0]}, Channels: {self.num_channels}, Preprocess: {self.preprocess_type}")

    def _load_and_split(self):
        loaded_count = 0
        for code in self.target_codes:
            fname = get_filename(self.condition, code)
            fpath = os.path.join(self.root, fname)

            if not os.path.exists(fpath):
                continue

            try:
                with np.load(fpath) as data:
                    if 'DE' in data:
                        sig = data['DE']
                    elif 'arr_0' in data:
                        sig = data['arr_0']
                    else:
                        found_sig = None
                        for k in data.files:
                            if k not in ['files', 'allow_pickle']:
                                found_sig = data[k]
                                break
                        if found_sig is None:
                            print(f"⚠️ No valid data found in {fname}")
                            continue
                        sig = found_sig
            except Exception as e:
                print(f"❌ Error loading {fname}: {e}")
                continue

            sig = sig.astype(np.float32).flatten()
            label_id = self.label_map[code]

            # 时间切分
            total_len = len(sig)
            split_point = int(total_len * self.split_ratio)

            if self.mode == "train_da":
                sig_segment = sig[:split_point]
            elif self.mode == "test_inductive":
                sig_segment = sig[split_point:]
            else:
                raise ValueError("Mode error")

            # 滑窗切片
            seg_len = len(sig_segment)
            max_start = seg_len - self.win

            if max_start < 0:
                continue

            starts = list(range(0, max_start + 1, self.calc_stride))

            # 限制每类样本数（取时间序列靠前的N个，保持时序一致性）
            if self.max_samples_per_class > 0:
                starts = starts[:self.max_samples_per_class]

            seg_idx = len(self._segments)
            self._segments.append({"sig": sig_segment, "label": label_id})
            for st in starts:
                self._win_index.append((seg_idx, st))

            loaded_count += 1

        print(f"   Samples generated: {len(self._win_index)}")

    def __len__(self):
        return len(self._win_index)

    def __getitem__(self, idx):
        seg_idx, start = self._win_index[idx]
        seg = self._segments[seg_idx]

        # 切取数据
        sig_raw = seg["sig"][start: start + self.win]

        # ---------------------------
        # 🔥 增强特征提取 (V8 核心)
        # ---------------------------

        # 1. 故障敏感特征向量 [3D]
        fault_features = compute_fault_features(sig_raw)

        # 2. 形状流 (SWT) - 针对形状突变
        # Z-score 归一化：消除幅值差异，只看波形
        sig_norm = (sig_raw - np.mean(sig_raw)) / (np.std(sig_raw) + 1e-9)

        if self.preprocess_type == 'raw':
            # 针对 w/o SWT 消融实验: 放弃时频通道，直接返回原始的 [1, L] 归一化序列
            feat_final = sig_norm[np.newaxis, :].astype(np.float32)
        elif self.preprocess_type == 'vmd':
            # VMD 对照
            feat_final = apply_vmd_features(sig_norm, K=8)
        elif self.preprocess_type == 'dwt':
            # DWT 对照 (单尺度)
            feat_final = apply_dwt_stack(sig_norm, level=max(self.swt_levels))
        else:
            # Default 'swt' (单尺度)
            feat_final = apply_swt_stack(sig_norm, level=max(self.swt_levels))

        return (
            torch.from_numpy(feat_final).float(),
            int(seg["label"]),
            torch.from_numpy(fault_features).float()  # 🔥 3D 特征向量 (替代原 1D LogRMS)
        )


# ==========================================
# 兼容性别名 (如果需要与 v7 接口兼容)
# ==========================================
PUDatasetDense = PUDatasetDenseV8
