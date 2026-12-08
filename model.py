# -*- coding: utf-8 -*-
"""models_v2.py
Enhanced WDCNN + ECA with Multi-Scale SWT Fusion Support

核心增强:
1. 支持可配置输入通道数 (适配多尺度 SWT 的通道)
2. 物理故障特征融合 (7维统计特征)
3. ECA 通道注意力机制

更新日志 (相对 models.py):
- WDCNN_BackboneV2: 支持物理特征输入
- DA_ModelV2: 适配 V8 数据集接口
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


# ==========================================
# 1. Attention Module: ECA
# ==========================================
class EfficientChannelAttention(nn.Module):
    def __init__(self, c, b=1, gamma=2):
        super(EfficientChannelAttention, self).__init__()
        import math
        t = int(abs((math.log(c, 2) + b) / gamma))
        k = t if t % 2 else t + 1
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.conv1 = nn.Conv1d(1, 1, kernel_size=k, padding=int(k/2), bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv1(y.transpose(-1, -2)).transpose(-1, -2)
        return x * self.sigmoid(y)


# ==========================================
# 2. GRL 实现 (梯度反转层)
# ==========================================
class ReverseLayerF(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None


# ==========================================
# 3. Backbone V2: WDCNN + 3D 故障特征融合
# ==========================================
class WDCNN_BackboneV2(nn.Module):
    """
    增强版 WDCNN Backbone V2 (Flexible)
    
    支持配置:
    - Attention: 'cbam' or 'eca' or None
    - Pooling: 'gap' (Avg) or 'gmp' (Max)
    - Fusion: 'concat' (Simple) or 'gated' (Smart)
    """

    def __init__(self, in_ch=24, fault_feat_dim=3, hidden_dim=256,
                 attention_type='cbam', pool_type='gap', fusion_type='concat', activation_type='relu',
                 feat_dropout=0.0):
        super(WDCNN_BackboneV2, self).__init__()

        self.fault_feat_dim = fault_feat_dim
        self.hidden_dim = hidden_dim
        self.attention_type = attention_type
        self.pool_type = pool_type
        self.fusion_type = fusion_type
        self.activation_type = activation_type

        # Define activation function
        if activation_type == 'leaky':
            self.act = nn.LeakyReLU(0.01, inplace=True)
        else:
            self.act = nn.ReLU(inplace=True)

        # Layer 1: Wide Kernel (64x1)
        self.layer1 = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=64, stride=16, padding=24),
            nn.BatchNorm1d(32),
            self.act,
            nn.MaxPool1d(2, 2)
        )

        # Layer 2-5: Small Kernels (3x1)
        self.layer2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64),
            self.act,
            nn.MaxPool1d(2, 2)
        )

        self.layer3 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            self.act,
            nn.MaxPool1d(2, 2)
        )

        self.layer4 = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            self.act,
            nn.MaxPool1d(2, 2)
        )

        self.layer5 = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            self.act,
        )

        # Attention Mechanism
        if self.attention_type == 'eca':
            self.attention = EfficientChannelAttention(128)
        else:
            self.attention = nn.Identity()

        # Pooling Layer
        if self.pool_type == 'gmp':
            self.pool = nn.AdaptiveMaxPool1d(1)
        else: # Default 'gap'
            self.pool = nn.AdaptiveAvgPool1d(1)
        
        # Feature dropout (after pooling, before fusion)
        self.feat_drop = nn.Dropout(feat_dropout) if feat_dropout > 0 else nn.Identity()

        # Fusion Layer
        self.cnn_feat_dim = 128
        
        if self.fusion_type == 'kan':
            # 双层MLP分支：7维物理特征 → FC(7,64)+BN+ReLU → FC(64,128)+BN+ReLU → 128维
            # 再与CNN的128维concat → FC(256) → 256维
            # 注：保持参数名'kan'避免改训练脚本，实际使用MLP
            if fault_feat_dim > 0:
                self.kan_branch = nn.Sequential(
                    nn.Linear(fault_feat_dim, 64),
                    nn.BatchNorm1d(64),
                    nn.ReLU(inplace=True),
                    nn.Linear(64, 128),
                    nn.BatchNorm1d(128),
                    nn.ReLU(inplace=True),
                )
                self.fc_fusion = nn.Sequential(
                    nn.Linear(self.cnn_feat_dim + 128, hidden_dim),  # 128+128=256 → 256
                    self.act,
                    nn.Dropout(0.2)
                )
            # fault_feat_dim=0时（--no_physical）使用统一的CNN投影层
        elif self.fusion_type == 'gated':
            # Gated Fusion: 学习物理特征的门控权重（保留旧逻辑供对比）
            self.gate_fc = nn.Sequential(
                nn.Linear(fault_feat_dim, 128),
                nn.Sigmoid()
            )
            self.fusion_fc = nn.Sequential(
                nn.Linear(128, hidden_dim),
                self.act,
                nn.Dropout(0.2)
            )
        else:  # 'concat': 旧方式，7维物理特征直接concat → FC(135,256)，用于消融对比
            self.fc_fusion = nn.Sequential(
                nn.Linear(self.cnn_feat_dim + fault_feat_dim, hidden_dim),
                self.act,
                nn.Dropout(0.2)
            )

        # Keep the no-physical projection in the module tree from the start.
        # Creating it lazily in forward would omit its parameters from an
        # optimizer that is constructed before the first batch.
        if fault_feat_dim == 0:
            self.fc_no_phys = nn.Sequential(
                nn.Linear(self.cnn_feat_dim, self.hidden_dim), self.act
            )

    def forward(self, x, fault_feat):
        """
        Args:
            x: SWT 特征 [B, C, L]
            fault_feat: 3D 故障特征 [B, 3] (LogRMS, Kurtosis, Crest)

        Returns:
            features: 融合特征 [B, hidden_dim]
        """
        # CNN Encoding
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.layer5(out)

        # Attention
        out = self.attention(out)

        # Global Pooling
        out = self.pool(out)
        out = out.view(out.size(0), -1)  # [B, 128]
        out = self.feat_drop(out)  # Feature dropout

        # 融合
        if fault_feat.dim() == 1:
            fault_feat = fault_feat.unsqueeze(0)

        if self.fusion_type == 'kan':
            if self.fault_feat_dim > 0:
                # 双层MLP分支：7维物理特征 → [B, 128]
                kan_out = self.kan_branch(fault_feat)
                # 双路concat：CNN(128) + MLP(128) → [B, 256]
                feat_cat = torch.cat([out, kan_out], dim=1)
                features = self.fc_fusion(feat_cat)  # [B, 256]
            else:
                # --no_physical 消融：无物理特征，直接映射CNN特征
                features = self.fc_no_phys(out)

        elif self.fusion_type == 'gated':
            phys_gate_factor = self.gate_fc(fault_feat)  # [B, 128]
            features = self.fusion_fc(out + phys_gate_factor)

        else:  # 'concat'：旧方式，7维直接concat
            if self.fault_feat_dim > 0:
                feat_cat = torch.cat([out, fault_feat], dim=1)  # [B, 135]
                features = self.fc_fusion(feat_cat)  # [B, 256]
            else:
                # --no_physical 消融
                features = self.fc_no_phys(out)

        return features


# ==========================================
# 3.5 Backbone Comparatives: Vanilla WDCNN & ResNet-1D
# ==========================================

class WDCNN_Vanilla(nn.Module):
    """
    最原始的 WDCNN (无注意力, 无物理机理融合, 无高级池化), 用于对比实验垫底。
    """
    def __init__(self, in_ch=24, hidden_dim=256):
        super().__init__()
        self.act = nn.ReLU(inplace=True)
        self.layer1 = nn.Sequential(nn.Conv1d(in_ch, 32, 64, 16, 24), nn.BatchNorm1d(32), self.act, nn.MaxPool1d(2, 2))
        self.layer2 = nn.Sequential(nn.Conv1d(32, 64, 3, 1, 1), nn.BatchNorm1d(64), self.act, nn.MaxPool1d(2, 2))
        self.layer3 = nn.Sequential(nn.Conv1d(64, 128, 3, 1, 1), nn.BatchNorm1d(128), self.act, nn.MaxPool1d(2, 2))
        self.layer4 = nn.Sequential(nn.Conv1d(128, 128, 3, 1, 1), nn.BatchNorm1d(128), self.act, nn.MaxPool1d(2, 2))
        self.layer5 = nn.Sequential(nn.Conv1d(128, 128, 3, 1, 1), nn.BatchNorm1d(128), self.act)
        self.pool = nn.AdaptiveAvgPool1d(1)
        # 完全抛弃 physical feat, 只做维度映射
        self.fc_fusion = nn.Sequential(nn.Linear(128, hidden_dim), self.act)

    def forward(self, x, fault_feat=None): # fault_feat 仅占位
        out = self.layer5(self.layer4(self.layer3(self.layer2(self.layer1(x)))))
        out = self.pool(out).view(out.size(0), -1)
        return self.fc_fusion(out)

class BasicBlock1D(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = nn.Conv1d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(nn.Conv1d(in_planes, planes, kernel_size=1, stride=stride, bias=False), nn.BatchNorm1d(planes))
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)

class ResNet1D_Backbone(nn.Module):
    """
    1D 版 ResNet-18 (无物理机理融合), 用于证明过深的网络容易由于高频噪声而造成源域过拟合。
    """
    def __init__(self, in_ch=24, hidden_dim=256):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv1d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc_fusion = nn.Sequential(nn.Linear(512, hidden_dim), nn.ReLU(inplace=True))

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for s in strides:
            layers.append(BasicBlock1D(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x, fault_feat=None):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.pool(out).view(out.size(0), -1)
        return self.fc_fusion(out)

# ==========================================
# 4. 完整模型 V2 (Feature + Classifier + Discriminator)
# ==========================================
class DA_ModelV2(nn.Module):
    """
    增强版域适应模型

    关键改动:
    1. 使用 WDCNN_BackboneV2
    2. 支持多尺度 SWT 输入
    3. 3D 故障特征输入
    """

    def __init__(self, num_classes=13, in_ch=8, fault_feat_dim=7,
                 attention_type='eca', pool_type='gap', fusion_type='concat', activation_type='leaky',
                 feat_dropout=0.0, backbone_type='wdcnn_v2'):
        """
        Args:
            num_classes: 分类数
            in_ch: SWT 通道数 (单尺度4级: 8)
            fault_feat_dim: 故障特征维度 (7维物理特征，0=--no_physical消融)
            attention_type: 'eca' | None
            pool_type: 'gap' | 'gmp'
            fusion_type: 'kan'（默认，KAN双路）| 'concat'（消融，旧FC方式）| 'gated'
            feat_dropout: CNN特征 dropout rate (0.0 = off)
            backbone_type: 'wdcnn_v2' (Ours) | 'resnet18' | 'vanilla_wdcnn'
        """
        super(DA_ModelV2, self).__init__()

        if backbone_type == 'wdcnn_v2':
            self.backbone = WDCNN_BackboneV2(
                in_ch=in_ch,
                fault_feat_dim=fault_feat_dim,
                hidden_dim=256,
                attention_type=attention_type,
                pool_type=pool_type,
                fusion_type=fusion_type,
                activation_type=activation_type,
                feat_dropout=feat_dropout
            )
        elif backbone_type == 'resnet18':
            self.backbone = ResNet1D_Backbone(in_ch=in_ch, hidden_dim=256)
        elif backbone_type == 'vanilla_wdcnn':
            self.backbone = WDCNN_Vanilla(in_ch=in_ch, hidden_dim=256)
        else:
            raise ValueError(f"Unknown backbone_type: {backbone_type}")

        # Define activation function
        if activation_type == 'leaky':
            act = nn.LeakyReLU(0.01, inplace=True)
        else:
            act = nn.ReLU(inplace=True)

        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            act,
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

        # 全局域判别器 (DANN)
        self.domain_discriminator = nn.Sequential(
            nn.Linear(256, 1024),
            nn.BatchNorm1d(1024),
            act,
            nn.Dropout(0.3),
            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            act,
            nn.Dropout(0.3),
            nn.Linear(1024, 1)  # 输出 Logit (BCEWithLogitsLoss)
        )

    def forward(self, x, fault_feat, alpha=1.0):
        """
        Args:
            x: SWT 特征 [B, C, L]
            fault_feat: 3D 故障特征 [B, 3]
            alpha: GRL 强度

        Returns:
            logits: 分类 logits [B, num_classes]
            domain_logits: 域判别 logits [B, 1]
            features: 融合特征 [B, 256]
        """
        # 1. 特征提取
        features = self.backbone(x, fault_feat)

        # 2. 分类预测
        logits = self.classifier(features)

        # 3. 域判别 (带有 GRL 层)
        reverse_features = ReverseLayerF.apply(features, alpha)
        domain_logits = self.domain_discriminator(reverse_features)

        return logits, domain_logits, features


# ==========================================
# 5. 兼容性别名
# ==========================================
DA_Model = DA_ModelV2
WDCNN_Backbone = WDCNN_BackboneV2
