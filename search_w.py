import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import csv
import json
import ast
import re

# =========================
# 配置区（按你实际路径改）
# =========================
CLIP_CSV = r"C:\Users\Lenovo\Desktop\image_CLEF\imagenet\clip_probs.csv"
DSAN_CSV = r"C:\Users\Lenovo\Desktop\sjtu\Prp\DSAN\caltech__imagenet__best__predictions.csv"
OUT_CSV  = r"C:\Users\Lenovo\Desktop\sjtu\Prp\DSAN\combined_predictions.csv"

TEXT = ['alcohol', 'bike', 'bird', 'boat', 'car', 'computer stuff',
        'dog', 'horse', 'motorbike', 'people', 'plane', 'school bus']
CLASS_TO_IDX = {c: i for i, c in enumerate(TEXT)}

EPS = 1e-12
CONF_TH = 0.80
EPOCHS = 300
LR = 0.01


# =========================
# 工具函数
# =========================
def parse_probs_cell(x):
    if isinstance(x, dict):
        return x
    if pd.isna(x):
        return {}
    s = str(x).strip()
    if not s:
        return {}
    try:
        return json.loads(s)
    except Exception:
        try:
            return ast.literal_eval(s)
        except Exception:
            return {}

def norm_slashes(s: str) -> str:
    s = str(s).strip()
    s = s.replace("\\", "/").replace("\n", "/")
    s = re.sub(r"/+", "/", s)
    return s

def make_key(fn: str) -> str:
    """
    统一成 <class>/<basename> 用于对齐
    """
    s = norm_slashes(fn)
    parts = [p for p in s.split("/") if p]
    if len(parts) >= 2:
        cls = parts[-2].strip().lower()
        base = parts[-1].strip().lower()
        return f"{cls}/{base}"
    elif len(parts) == 1:
        return parts[0].strip().lower()
    else:
        return ""

def ensure_columns(df: pd.DataFrame, cols, fill_value=0.0):
    for c in cols:
        if c not in df.columns:
            df[c] = fill_value
    return df

def extract_true_label_from_key(key: str) -> int:
    cls = key.split("/")[0].strip().lower()
    if cls not in CLASS_TO_IDX:
        raise ValueError(f"无法从 key 解析类别：{key} -> {cls} 不在 TEXT 类别表中")
    return CLASS_TO_IDX[cls]

def fix_all_zero_rows(p: torch.Tensor) -> torch.Tensor:
    row_sum = p.sum(dim=1, keepdim=True)
    zero_mask = (row_sum <= 0)
    if zero_mask.any():
        p = p.clone()
        p[zero_mask.squeeze(1)] = 1.0 / p.size(1)
    p = p / (p.sum(dim=1, keepdim=True) + EPS)
    return p


# =========================
# 读取数据
# =========================
clip_df = pd.read_csv(CLIP_CSV)
dsan_df = pd.read_csv(DSAN_CSV)

if "filename" not in clip_df.columns:
    raise ValueError(f"CLIP CSV 缺少 filename 列，实际列: {clip_df.columns.tolist()}")

if "filename" not in dsan_df.columns or "probs" not in dsan_df.columns:
    raise ValueError(f"DSAN CSV 需要包含 filename 和 probs 列，实际列: {dsan_df.columns.tolist()}")

# key 对齐列
clip_df["filename"] = clip_df["filename"].astype(str)
dsan_df["filename"] = dsan_df["filename"].astype(str)
clip_df["key"] = clip_df["filename"].apply(make_key)
dsan_df["key"] = dsan_df["filename"].apply(make_key)

clip_df = clip_df[clip_df["key"] != ""].copy()
dsan_df = dsan_df[dsan_df["key"] != ""].copy()

# CLIP：确保 12 列存在
clip_df = ensure_columns(clip_df, TEXT, fill_value=0.0)
clip_df[TEXT] = clip_df[TEXT].fillna(0.0).astype(np.float32)

# DSAN：展开 probs -> 12 列
probs_series = dsan_df["probs"].apply(parse_probs_cell)
probs_expanded = probs_series.apply(pd.Series)

for c in TEXT:
    if c not in probs_expanded.columns:
        probs_expanded[c] = 0.0

probs_expanded = probs_expanded[TEXT].fillna(0.0).astype(np.float32)
dsan_clean = pd.concat([dsan_df[["key"]].reset_index(drop=True),
                        probs_expanded.reset_index(drop=True)], axis=1)

# =========================
# merge：让两边的 12 列带后缀，避免重名
# =========================
clip_part = clip_df[["key", "filename"] + TEXT].copy()
dsan_part = dsan_clean[["key"] + TEXT].copy()

merged = pd.merge(
    clip_part,
    dsan_part,
    on="key",
    how="inner",
    suffixes=("_clip", "_dsan")
)

if len(merged) == 0:
    inter = set(clip_df["key"]) & set(dsan_clean["key"])
    raise ValueError(
        "CLIP 与 DSAN 的 key 没有任何交集。\n"
        f"CLIP key 示例: {clip_df['key'].head(5).tolist()}\n"
        f"DSAN key 示例: {dsan_clean['key'].head(5).tolist()}\n"
        f"key 交集数量: {len(inter)}\n"
        "请确认两份 CSV 是否来自同一批图片。"
    )

print(f"[对齐] CLIP={len(clip_df)} DSAN={len(dsan_df)} 交集={len(merged)}")

# =========================
# 构造张量（注意：此时列名是 xxx_clip / xxx_dsan）
# =========================
clip_cols = [f"{c}_clip" for c in TEXT]
dsan_cols = [f"{c}_dsan" for c in TEXT]

# 防御：若 merge 没产生后缀（极少见），就退回裸列名
for c in TEXT:
    if f"{c}_clip" not in merged.columns and c in merged.columns:
        clip_cols = TEXT
        break
for c in TEXT:
    if f"{c}_dsan" not in merged.columns and c in merged.columns:
        dsan_cols = TEXT
        break

filenames = merged["filename"].tolist()
keys = merged["key"].tolist()

clip_probs = torch.tensor(merged[clip_cols].values, dtype=torch.float32)
dsan_probs = torch.tensor(merged[dsan_cols].values, dtype=torch.float32)

clip_probs = torch.clamp(clip_probs, min=0.0)
dsan_probs = torch.clamp(dsan_probs, min=0.0)

clip_probs = fix_all_zero_rows(clip_probs)
dsan_probs = fix_all_zero_rows(dsan_probs)

true_labels = torch.tensor([extract_true_label_from_key(k) for k in keys], dtype=torch.long)

clip_logits = torch.log(clip_probs + EPS)
dsan_logits = torch.log(dsan_probs + EPS)

# =========================
# 高置信一致伪标签
# =========================
clip_np = clip_probs.cpu().numpy()
dsan_np = dsan_probs.cpu().numpy()

clip_max = clip_np.max(axis=1)
dsan_max = dsan_np.max(axis=1)
clip_pred = clip_np.argmax(axis=1)
dsan_pred = dsan_np.argmax(axis=1)

conf_mask = (clip_max >= CONF_TH) & (dsan_max >= CONF_TH) & (clip_pred == dsan_pred)
n_conf = int(conf_mask.sum())
print(f"用于训练权重的高置信一致样本数：{n_conf} / {len(conf_mask)} (阈值={CONF_TH})")

# =========================
# 训练融合权重
# =========================
w = nn.Parameter(torch.tensor([1.0, 1.0], dtype=torch.float32))
optimizer = torch.optim.Adam([w], lr=LR)
criterion = nn.CrossEntropyLoss()

if n_conf > 0:
    pseudo_labels = torch.tensor(clip_pred[conf_mask], dtype=torch.long)
    clip_train = clip_logits[conf_mask]
    dsan_train = dsan_logits[conf_mask]
else:
    print("[回退] 高置信一致样本为 0，将使用全部样本的 CLIP 预测作为伪标签训练融合权重。")
    pseudo_labels = torch.tensor(clip_pred, dtype=torch.long)
    clip_train = clip_logits
    dsan_train = dsan_logits

for epoch in range(EPOCHS):
    optimizer.zero_grad()
    weights = torch.softmax(w, dim=0)
    comb = weights[0] * clip_train + weights[1] * dsan_train
    loss = criterion(comb, pseudo_labels)
    loss.backward()
    optimizer.step()

    if epoch % 50 == 0:
        ww = torch.softmax(w.detach(), dim=0).cpu().numpy()
        print(f"Epoch {epoch}, Loss={loss.item():.4f}, w={ww}")

# =========================
# 评估与导出
# =========================
with torch.no_grad():
    weights = torch.softmax(w, dim=0)
    final_logits = weights[0] * clip_logits + weights[1] * dsan_logits

    pred_fuse = final_logits.argmax(dim=1)
    acc_fuse = (pred_fuse == true_labels).float().mean().item()
    acc_clip = (clip_logits.argmax(dim=1) == true_labels).float().mean().item()
    acc_dsan = (dsan_logits.argmax(dim=1) == true_labels).float().mean().item()

print("\n======= 最终结果（交集样本上）=======")
print(f"CLIP 单独准确率：{acc_clip:.4f}")
print(f"DSAN 单独准确率：{acc_dsan:.4f}")
print(f"融合权重：CLIP={weights[0].item():.4f}, DSAN={weights[1].item():.4f}")
print(f"融合准确率：{acc_fuse:.4f}")

final_probs = torch.softmax(final_logits, dim=1).cpu().numpy()

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["filename"] + TEXT)
    for i, fn in enumerate(filenames):
        writer.writerow([fn] + [f"{p:.6f}" for p in final_probs[i]])

print(f"\n✅ 融合预测结果已导出至：{OUT_CSV}")
print(f"最终模型预测的准确率（Fusion）：{acc_fuse:.4f}")
