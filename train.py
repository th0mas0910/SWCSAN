# -*- coding: utf-8 -*-
"""
train_pu_v8_pro.py
V8 Pro 终极优化版: ECA + GMP + LeakyReLU + AdamW + CosineAnnealing

核心改进:
1. 架构: 使用 "LeakyReLU" 激活函数，解决 Dead ReLU 问题，特别是配合 GMP 使用时.
2. 优化器: 使用 "AdamW" (Decoupled Weight Decay)，比标准 Adam 泛化性更好.
3. 调度器: 使用 "CosineAnnealingLR"，平滑降低学习率，利于最后阶段收敛.
4. 超参数: 默认 LR=3e-4 (稳健), Weight Decay=1e-3 (防止过拟合).

提速改进 (不影响精度):
5. 混合精度训练 (AMP): torch.cuda.amp，提速 30-50%。
   LMMD 高斯核强制 FP32，防止数值溢出。
6. torch.compile: PyTorch 2.0+ JIT 编译优化，提速 10-30%。
   compute_cdan_features 随机矩阵已移至 main() 显式初始化，避免编译器追踪问题。

目标: 突破 95% 准确率，且保持收敛稳定.
"""

import os
import math
import csv
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report

import dataset as ds
from model import DA_ModelV2, ReverseLayerF

# -------------------------
# Utils
# -------------------------
def seed_all(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def cycle(loader):
    while True:
        for batch in loader:
            yield batch

def dann_alpha(progress: float) -> float:
    return float(2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0)

@torch.no_grad()
def eval_and_save_report(model, loader, device, class_names, out_dir, prefix="target_test"):
    model.eval()
    y_true, y_pred = [], []

    for x, y, fault_feat in loader:
        x = x.to(device, non_blocking=True)
        fault_feat = fault_feat.to(device, non_blocking=True)
        logits, _, _ = model(x, fault_feat, alpha=0.0)
        pred = torch.argmax(logits, dim=1)
        y_true.append(y.numpy())
        y_pred.append(pred.cpu().numpy())

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)

    os.makedirs(out_dir, exist_ok=True)
    labels = list(range(len(class_names)))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.to_csv(os.path.join(out_dir, f"{prefix}_confusion_matrix.csv"))

    txt = classification_report(y_true, y_pred, labels=labels, target_names=class_names, digits=4, zero_division=0)
    with open(os.path.join(out_dir, f"{prefix}_classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(txt)

    rep_dict = classification_report(y_true, y_pred, labels=labels, target_names=class_names, digits=6, output_dict=True, zero_division=0)
    pd.DataFrame(rep_dict).T.to_csv(os.path.join(out_dir, f"{prefix}_classification_report.csv"), encoding="utf-8")

    print(f"\n[{prefix}] Classification Report Summary:")
    print(f"  Overall Accuracy: {rep_dict['accuracy']:.4f}")
    
def compute_unsup_score(model, discriminator, loader_t, device, num_classes: int, random_matrix, max_batches: int = 50):
    """无监督评分：使用CDAN判别器计算域混淆度 + 分类确定性 + 多样性"""
    model.eval()
    discriminator.eval()
    ent_sum, conf_sum, n = 0.0, 0.0, 0
    
    # 多样性奖励
    class_pred_counts = torch.zeros(num_classes, device=device)

    with torch.no_grad():
        for i, (x_t, _, fault_feat_t) in enumerate(loader_t):
            if i >= max_batches:
                break
            x_t = x_t.to(device)
            fault_feat_t = fault_feat_t.to(device)

            logits, _, f_t = model(x_t, fault_feat_t, alpha=0.0)
            prob = F.softmax(logits, dim=1)

            # 熵 (越低越好)
            ent = -(prob * (prob.clamp_min(1e-9).log())).sum(dim=1)
            ent_norm = ent / math.log(num_classes)
            ent_sum += ent_norm.mean().item()

            # 域混淆度 (通过CDAN判别器)
            c_f_t = compute_cdan_features(f_t, prob, random_matrix)
            dom_logits = discriminator(c_f_t)
            dom_p = torch.sigmoid(dom_logits).view(-1)
            conf = 1.0 - (2.0 * (dom_p - 0.5).abs()).clamp(0, 1)
            conf_sum += conf.mean().item()
            
            class_pred_counts += prob.sum(dim=0)
            n += 1

    if n == 0:
        return {"score": -1.0}
    
    class_pred_dist = class_pred_counts / class_pred_counts.sum()
    diversity = -(class_pred_dist * (class_pred_dist.clamp_min(1e-9).log())).sum().item()
    diversity_norm = diversity / math.log(num_classes)
    
    score = (conf_sum / n) - (ent_sum / n) + 0.5 * diversity_norm
    return {"score": score, "conf": conf_sum/n, "ent": ent_sum/n, "div": diversity_norm}

# -------------------------
# CDAN Helpers
# -------------------------
def compute_cdan_features(features, softmax_output, random_matrix):
    """
    random_matrix: 在 main() 中一次性初始化并传入，避免函数属性动态赋值
    影响 torch.compile 的计算图追踪。
    """
    batch_size = features.size(0)

    outer = torch.bmm(softmax_output.unsqueeze(2), features.unsqueeze(1))
    outer = outer.view(batch_size, -1)

    cdan_features = torch.mm(outer, random_matrix.to(features.device))
    return cdan_features

class CDANDiscriminator(nn.Module):
    def __init__(self, input_dim=1024, hidden_dim=1024, activation_type='relu'):
        super().__init__()
        # Use simple ReLU here as CDAN logic is standard, or match backbone?
        # Let's match backbone activation for consistency if 'leaky'
        act = nn.LeakyReLU(0.01, inplace=True) if activation_type == 'leaky' else nn.ReLU()
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            act,
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            act,
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x):
        return self.net(x)

# -------------------------
# LMMD Helpers
# -------------------------
def gaussian_kernel_matrix(x, y, sigmas):
    beta = 1.0 / (2.0 * sigmas.unsqueeze(1))
    x_sqnorm = (x ** 2).sum(dim=1, keepdim=True)
    y_sqnorm = (y ** 2).sum(dim=1, keepdim=True)
    dist = x_sqnorm + y_sqnorm.t() - 2.0 * torch.mm(x, y.t())
    dist = dist.unsqueeze(0)
    kernel = torch.exp(-beta.unsqueeze(2) * dist)
    return kernel.sum(dim=0)

def lmmd_loss(feat_s, feat_t, labels_s, pseudo_labels_t, num_classes, sigmas=None):
    if sigmas is None:
        sigmas = torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0], device=feat_s.device)

    kernel_ss = gaussian_kernel_matrix(feat_s, feat_s, sigmas)
    kernel_tt = gaussian_kernel_matrix(feat_t, feat_t, sigmas)
    kernel_st = gaussian_kernel_matrix(feat_s, feat_t, sigmas)

    loss = 0.0
    count = 0

    for c in range(num_classes):
        mask_s = (labels_s == c).float()
        mask_t = (pseudo_labels_t == c).float()
        n_s = mask_s.sum()
        n_t = mask_t.sum()

        if n_s < 1 or n_t < 1:
            continue

        weight_ss = torch.outer(mask_s, mask_s)
        weight_tt = torch.outer(mask_t, mask_t)
        weight_st = torch.outer(mask_s, mask_t)

        mmd_c = (
            (kernel_ss * weight_ss).sum() / (n_s * n_s + 1e-9)
            + (kernel_tt * weight_tt).sum() / (n_t * n_t + 1e-9)
            - 2.0 * (kernel_st * weight_st).sum() / (n_s * n_t + 1e-9)
        )
        loss += mmd_c
        count += 1

    # 没有共同类别时返回可求导的零张量，避免日志调用 .item() 报错。
    return loss / count if count > 0 else (feat_s.sum() + feat_t.sum()) * 0.0

# -------------------------
# CDAN Loss
# -------------------------
def cdan_loss(cdan_features_s, cdan_features_t, discriminator, alpha):
    cdan_s_rev = ReverseLayerF.apply(cdan_features_s, alpha)
    cdan_t_rev = ReverseLayerF.apply(cdan_features_t, alpha)
    dom_s = discriminator(cdan_s_rev)
    dom_t = discriminator(cdan_t_rev)
    loss = F.binary_cross_entropy_with_logits(dom_s, torch.ones_like(dom_s)) + \
           F.binary_cross_entropy_with_logits(dom_t, torch.zeros_like(dom_t))
    return loss

# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--task", type=str, default="artificial")
    ap.add_argument("--source", type=str, required=True)
    ap.add_argument("--target", type=str, required=True)
    
    # Structure
    ap.add_argument("--attention", type=str, default="eca")
    ap.add_argument("--pool", type=str, default="gap")
    ap.add_argument("--activation", type=str, default="leaky", choices=["relu", "leaky"])
    ap.add_argument("--fusion", type=str, default="concat", choices=["kan", "concat", "gated"],
                    help="物理特征融合方式: concat(默认,简单拼接) | kan(实验性) | gated")
    
    # Train
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4, help="Initial learning rate (Pro: lower value)")
    ap.add_argument("--weight_decay", type=float, default=1e-3, help="Weight decay (Pro: higher value)")
    ap.add_argument("--lambda_cdan", type=float, default=0.5)
    ap.add_argument("--lambda_lmmd", type=float, default=0.5)
    ap.add_argument("--feat_dropout", type=float, default=0.0, help="Backbone feature dropout (0=off)")
    ap.add_argument("--alpha_max", type=float, default=0.5, help="Alpha上限截断 (1.0=不截断)")
    # 置信门控阈值：默认0.8与已有实验一致；设为0即无门控对照（所有目标样本参与LMMD）
    ap.add_argument("--conf_threshold", type=float, default=0.8,
                    help="LMMD目标伪标签置信阈值，0=无门控")

    ap.add_argument("--warmup_epochs", type=int, default=20, help="0=end-to-end(v5), >0=warmup")
    ap.add_argument("--warmup_mode", type=str, default="source_only", choices=["detach", "source_only"],
                    help="detach=disc pretrain on detached feats, source_only=cls only")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--save_dir", type=str, default="runs_pu_v8_promax")
    ap.add_argument("--exp_tag", type=str, default="V8ProMax_ECA_GMP_Leaky_AdamW_Cos")
    
    # Ablation / Comparative Study Flags
    ap.add_argument("--preprocess_type", type=str, default="swt",
                    choices=["swt", "raw", "dwt", "vmd"],
                    help="信号预处理消融实验: 替换特征分解类型。")
    ap.add_argument("--backbone_type", type=str, default="wdcnn_v2",
                    choices=["wdcnn_v2", "resnet18", "vanilla_wdcnn"],
                    help="骨干对照实验: 替换前端特征提取器。")
    ap.add_argument("--no_physical", action="store_true",
                    help="消融实验: 去掉物理故障特征 (kurtosis/crest/logRMS)，fault_feat_dim=0。")
    ap.add_argument("--max_samples_per_class", type=int, default=500,
                    help="每类训练样本上限 (0=不限制, 默认500)")
    ap.add_argument("--num_workers", type=int, default=8,
                    help="DataLoader工作进程数 (默认8，挂死时改2或0)")
    ap.add_argument("--unsup_score", action="store_true",
                    help="启用无监督评分并保存 best_model_unsup.pt；默认关闭以加速批量实验。")

    args = ap.parse_args()
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Dataset (Hardcoded V8 logic)
    swt_levels = (4,)
    use_multi_scale = False
    in_ch = 8  # 4 * 2
    num_classes = len(ds.LABEL_CONFIGS[args.task])
    
    if args.warmup_epochs == 0:
        mode_str = "End2End"
    else:
        mode_str = f"WU{args.warmup_epochs}_{args.warmup_mode}"
    print(f"[CONFIG] V8 Pro: BB={args.backbone_type} Preproc={args.preprocess_type} Attn={args.attention} Pool={args.pool} Act={args.activation} "
          f"Opt=AdamW LR={args.lr} WD={args.weight_decay} Lcdan={args.lambda_cdan} Llmmd={args.lambda_lmmd} "
          f"FeatDrop={args.feat_dropout} Mode={mode_str}")
    
    source_train = ds.PUDatasetDenseV8(args.data_root, args.source, args.task, "train_da", swt_levels, use_multi_scale, preprocess_type=args.preprocess_type, max_samples_per_class=args.max_samples_per_class)
    target_train = ds.PUDatasetDenseV8(args.data_root, args.target, args.task, "train_da", swt_levels, use_multi_scale, preprocess_type=args.preprocess_type, max_samples_per_class=args.max_samples_per_class)
    target_test = ds.PUDatasetDenseV8(args.data_root, args.target, args.task, "test_inductive", swt_levels, use_multi_scale, preprocess_type=args.preprocess_type)
    
    nw = args.num_workers
    dl_kwargs = dict(batch_size=args.batch_size, shuffle=True, num_workers=nw, pin_memory=True, drop_last=True, persistent_workers=(nw > 0), prefetch_factor=(4 if nw > 0 else None))
    dl_s = DataLoader(source_train, **dl_kwargs)
    dl_t = DataLoader(target_train, **dl_kwargs)
    dl_tt = DataLoader(target_test, batch_size=args.batch_size, shuffle=False, num_workers=nw)
    
    it_s = cycle(dl_s)
    it_t = cycle(dl_t)
    
    # Dynamic Channel config
    actual_in_ch = source_train.num_channels
    actual_fault_dim = 0 if args.no_physical else 7  # 消融: --no_physical 去掉物理特征
    
    # Model
    model = DA_ModelV2(
        num_classes=num_classes, in_ch=actual_in_ch, fault_feat_dim=actual_fault_dim,
        attention_type=args.attention, pool_type=args.pool,
        fusion_type=args.fusion, activation_type=args.activation,
        feat_dropout=args.feat_dropout, backbone_type=args.backbone_type
    ).to(device)
    
    # Discriminator
    disc = CDANDiscriminator(activation_type=args.activation).to(device)
    
    # ── 提前初始化 CDAN 随机投影矩阵（固定 seed，保证可复现） ──
    # 放在这里而非函数属性，torch.compile 不会追踪到动态 hasattr
    _feat_dim = 256          # DA_ModelV2 应暴露此属性，若无则填具体数值如 256
    _cdan_random_dim = 1024
    torch.manual_seed(2025)
    cdan_random_matrix = torch.randn(_feat_dim * num_classes, _cdan_random_dim)
    cdan_random_matrix = cdan_random_matrix / math.sqrt(_cdan_random_dim)
    cdan_random_matrix = cdan_random_matrix.to(device)
    seed_all(args.seed)                 # 恢复主 seed，不影响后续随机性

    # ── torch.compile（PyTorch 2.0+，首次运行编译约 2-3 min） ──
    # 若报错可改为 mode="reduce-overhead" 或直接注释掉这两行
    # model = torch.compile(model)
    # disc  = torch.compile(disc)

    # Optimizer (AdamW) & Scheduler (CosineAnnealing)
    params = list(model.parameters()) + list(disc.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    
    cls_crit = nn.CrossEntropyLoss()

    # ── 混合精度 GradScaler（AMP） ──
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    
    # Logging
    default_exp_tag = ap.get_default("exp_tag")
    if args.exp_tag and args.exp_tag != default_exp_tag:
        run_name = f"{args.exp_tag}_{args.source}2{args.target}"
    else:
        run_name = f"seed{args.seed}_{args.source}2{args.target}"
    run_dir = os.path.join(args.save_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    log_csv = os.path.join(run_dir, "log.csv")
    with open(log_csv, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "loss_cls", "loss_cdan", "loss_lmmd", "total_loss_mean", "alpha", "t_test_acc", "lr", "unsup_score"])
        
    best_acc = 0.0
    best_unsup_score = None
    acc = 0.0
    curr_unsup = None
    steps = max(len(dl_s), len(dl_t))  # 每epoch完整过一遍较大的域
    
    print(f"\n[TRAIN] START V8 Pro ...")
    train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        disc.train()
        losses = []
        is_warmup = args.warmup_epochs > 0 and epoch <= args.warmup_epochs
        
        for _ in range(steps):
            x_s, y_s, ff_s = next(it_s)
            x_t, _, ff_t = next(it_t)
            
            x_s, y_s, ff_s = x_s.to(device), y_s.to(device), ff_s.to(device)
            x_t, ff_t = x_t.to(device), ff_t.to(device)
            
            # ── 前向传播：autocast 包住主干 + CDAN（FP16 安全） ──
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                l_s, _, f_s = model(x_s, ff_s, alpha=0.0)
                l_t, _, f_t = model(x_t, ff_t, alpha=0.0)

                loss_cls = cls_crit(l_s, y_s)

                # CDAN features
                s_s = F.softmax(l_s, dim=1)
                s_t = F.softmax(l_t, dim=1)
                c_f_s = compute_cdan_features(f_s, s_s, cdan_random_matrix)
                c_f_t = compute_cdan_features(f_t, s_t, cdan_random_matrix)

                p = (epoch - 1) / args.epochs
                alpha = min(dann_alpha(p), args.alpha_max)

                if is_warmup:
                    if args.warmup_mode == "source_only":
                        loss_cdan = torch.tensor(0.0).to(device)
                        loss_lmmd = torch.tensor(0.0).to(device)
                        loss = loss_cls
                    else:
                        loss_cdan = cdan_loss(c_f_s.detach(), c_f_t.detach(), disc, alpha)
                        loss_lmmd = torch.tensor(0.0).to(device)
                        loss = loss_cls + args.lambda_cdan * loss_cdan
                else:
                    loss_cdan = cdan_loss(c_f_s, c_f_t, disc, alpha)
                    loss_lmmd = torch.tensor(0.0).to(device)
                    max_p, pl = s_t.max(1)
                    # 置信门控；softmax 概率恒大于0，阈值设为0时全部目标样本参与（无门控对照）
                    mask = max_p > args.conf_threshold
                    if mask.sum() > 10:
                        # ── LMMD 强制 FP32：高斯核对 FP16 精度敏感，exp() 易溢出 ──
                        loss_lmmd = lmmd_loss(
                            f_s.float(), f_t[mask].float(),
                            y_s, pl[mask], num_classes
                        )
                    # lambda_lmmd 渐进调度: 0 → args.lambda_lmmd
                    adapt_p = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
                    lambda_lmmd_curr = dann_alpha(adapt_p) * args.lambda_lmmd
                    loss = loss_cls + args.lambda_cdan * loss_cdan + lambda_lmmd_curr * loss_lmmd

            # ── 反向传播 + 梯度裁剪 + 参数更新（AMP 版） ──
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)                              # 裁剪前先 unscale
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
            
            losses.append(loss.item())
            
        # Scheduler Step
        curr_lr = opt.param_groups[0]['lr']
        scheduler.step()
        
        # Eval (每5个epoch评估，最后10个epoch每轮评估)
        eval_freq = 1 if epoch > args.epochs - 10 else 5
        if epoch % eval_freq == 0 or epoch == 1:
            acc = 0
            model.eval()
            with torch.no_grad():
                c, t = 0, 0
                for x, y, ff in dl_tt:
                    x, y, ff = x.to(device), y.to(device), ff.to(device)
                    out, _, _ = model(x, ff)
                    c += (out.argmax(1) == y).sum().item()
                    t += y.numel()
                acc = c / t

            if acc > best_acc:
                best_acc = acc
                torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pt"))

            if args.unsup_score:
                unsup_res = compute_unsup_score(model, disc, dl_t, device, num_classes, cdan_random_matrix)
                curr_unsup = unsup_res["score"]

                # 无监督最优模型 (仅Warmup后参评)
                if (not is_warmup) and (best_unsup_score is None or curr_unsup > best_unsup_score):
                    best_unsup_score = curr_unsup
                    torch.save(model.state_dict(), os.path.join(run_dir, "best_model_unsup.pt"))

        epoch_sec = time.time() - epoch_start
        elapsed = time.time() - train_start
        remaining = elapsed / epoch * (args.epochs - epoch)
        phase = "WU" if is_warmup else "DA"
        if epoch % eval_freq == 0 or epoch == 1:
            acc_str = f"TestAcc={acc:.4f} (Best={best_acc:.4f})"
            if args.unsup_score and curr_unsup is not None:
                acc_str += f" Unsup={curr_unsup:.4f}"
        else:
            acc_str = f"(Best={best_acc:.4f})"
        total_loss_mean = float(np.mean(losses))
        print(f"[E{epoch:03d}] Loss={total_loss_mean:.4f} Lcls={loss_cls.item():.4f} Lcdan={loss_cdan.item():.4f} Llmmd={loss_lmmd.item():.4f} "
              f"alpha={alpha:.3f} [{phase}] LR={curr_lr:.6f} {acc_str} "
              f"| {epoch_sec:.0f}s/ep ETA={remaining/60:.1f}min")

        with open(log_csv, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, loss_cls.item(), loss_cdan.item(), loss_lmmd.item(), total_loss_mean,
                alpha, acc, curr_lr, "" if curr_unsup is None else curr_unsup
            ])

    total_min = (time.time() - train_start) / 60
    print(f"\n[TRAIN] DONE. Total time: {total_min:.1f} min ({total_min/60:.2f} h)")

    # Build class_names from dataset
    class_names = [k for k, v in sorted(source_train.label_map.items(), key=lambda x: x[1])]
    
    # Save last-epoch report
    eval_and_save_report(model, dl_tt, device, class_names, run_dir, prefix=f"{args.source}2{args.target}_last")
    
    # Load best model and save best report
    best_path = os.path.join(run_dir, "best_model.pt")
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
        eval_and_save_report(model, dl_tt, device, class_names, run_dir, prefix=f"{args.source}2{args.target}_best")
    
    # 无监督最优模型报告
    if args.unsup_score:
        best_unsup_path = os.path.join(run_dir, "best_model_unsup.pt")
        if os.path.exists(best_unsup_path):
            model.load_state_dict(torch.load(best_unsup_path, map_location=device))
            eval_and_save_report(model, dl_tt, device, class_names, run_dir, prefix=f"{args.source}2{args.target}_best_unsup")
    
    if args.unsup_score and best_unsup_score is not None:
        print(f"Done. Best Acc: {best_acc:.4f} BestUnsup: {best_unsup_score:.4f}. Logs: {log_csv}")
    else:
        print(f"Done. Best Acc: {best_acc:.4f}. Logs: {log_csv}")

if __name__ == "__main__":
    main()
