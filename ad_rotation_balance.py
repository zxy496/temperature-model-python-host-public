# -*- coding: utf-8 -*-
# AD 槽位偏置均衡化脚本 v2
#
# 输入: D_all_features.csv（只读，不会被修改）
# 输出: D_all_features_balanced.csv（新建文件，与输入同目录）
# 修改内容: 仅对 AD1_res~AD6_res 共6列做 per-sample 循环移位
#
# 核心逻辑（修正版）：
#   1. 先判断每个样本的真实最热传感器（AD1~AD6 vs AD7）
#      - AD7（主传/中心）最热 → 跳过，不旋转，保持原样
#      - AD1~AD6 之一最热   → 参与旋转均衡化
#   2. 对参与旋转的样本，先确定输出时各 AD1~AD6 各占几个（严格均匀），
#      再根据"目标热点位置"反推每个样本需要移几位，保证结果精确均匀。
#
# 旋转方向说明:
#   shift=1: [AD1,AD2,AD3,AD4,AD5,AD6] -> [AD2,AD3,AD4,AD5,AD6,AD1]
#   即原来 AD2 的数据移到 AD1 列 → 热点向前移一位
#
# 用法: python ad_rotation_balance.py

import pandas as pd
import numpy as np

# ── 路径配置（只改这里）────────────────────────────────────────────────────────
INPUT_CSV  = r"F:\温度模型\面板温度实验数据汇总\五月新数据-副本\特征0518\features_v0518.csv"
OUTPUT_CSV = r"F:\温度模型\面板温度实验数据汇总\五月新数据-副本\特征0518\features_v0518_balanced.csv"
RANDOM_SEED = 42

RES_COLS = ["AD1_res", "AD2_res", "AD3_res", "AD4_res", "AD5_res", "AD6_res"]


def detect_hot_sensor(group_df):
    """检测该样本真实最热传感器。
    返回值：
      0~5  → AD1~AD6 中的某个最热（可参与旋转）
      6    → AD7（中心主传）最热，跳过旋转
    """
    ring_res = group_df[RES_COLS].mean()          # AD1~AD6 相对环形均值的残差均值
    # Center_Ring = AD7_temp - ring_mean（新特征方案中直接提供，无需再手动相减）
    ad7_res  = group_df["Center_Ring"].mean()
    if ad7_res > ring_res.max():
        return 6  # AD7 最热
    return int(ring_res.argmax())  # 0~5


def apply_cyclic_shift(values_2d, shift):
    """对 N×6 矩阵做列循环右移 shift 位（即热点向右平移 shift 个槽位）。

    右移 shift 位：原第 i 列 → 新第 (i+shift)%6 列
    等价于 np.roll(axis=1, shift=shift)。
    shift=0 原样返回。

    验证（cur=2 热点在 AD3，tgt=0 目标 AD1，shift=(0-2)%6=4）：
      np.roll([_,_,HOT,_,_,_], shift=4) → [_,_,_,_,_,_,HOT 在索引 (2+4)%6=0] ✓
    """
    if shift == 0:
        return values_2d
    return np.roll(values_2d, shift=shift, axis=1)


def main():
    print(f"加载数据: {INPUT_CSV}")
    df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]

    required = RES_COLS + ["Sample_ID", "Center_Ring"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV 缺少必要列: {missing}")

    rng = np.random.default_rng(RANDOM_SEED)
    sample_ids = df["Sample_ID"].unique()

    # ── Step 1: 逐样本检测最热传感器 ────────────────────────────────────────────
    hot_sensor = {}
    for sid in sample_ids:
        hot_sensor[sid] = detect_hot_sensor(df[df["Sample_ID"] == sid])

    ad7_hot_ids  = [s for s in sample_ids if hot_sensor[s] == 6]
    ring_hot_ids = [s for s in sample_ids if hot_sensor[s] != 6]
    n_ad7  = len(ad7_hot_ids)
    n_ring = len(ring_hot_ids)

    print(f"\n[样本分类]")
    print(f"  AD7（中心）最热: {n_ad7:3d} 个样本 → 不旋转，保持原样")
    print(f"  AD1~AD6 最热  : {n_ring:3d} 个样本 → 参与均衡化旋转")

    # 改动前热点分布（仅 AD1~AD6 热的样本）
    print(f"\n[改动前] AD1~AD6 热点分布（共 {n_ring} 个样本）:")
    before_hot = [hot_sensor[s] for s in ring_hot_ids]
    for i, cnt in enumerate(np.bincount(before_hot, minlength=6)):
        print(f"  AD{i+1}: {cnt:3d} 个样本")

    # ── Step 2: 为参与旋转的样本严格均匀分配目标热点位置 ────────────────────────
    # 构造均匀的目标位置列表：各 AD 出现 floor(n/6) 或 ceil(n/6) 次
    q, r = divmod(n_ring, 6)
    targets = []
    for pos in range(6):
        targets.extend([pos] * (q + (1 if pos < r else 0)))
    rng.shuffle(targets)  # 随机打乱，再和样本一一对应

    # 对每个参与旋转的样本，根据 (目标位置 - 当前热点) % 6 计算移位量
    sample_to_shift = {}
    for sid, tgt in zip(ring_hot_ids, targets):
        cur = hot_sensor[sid]          # 当前热点位置 0~5
        shift = (tgt - cur) % 6       # 需要左移多少位
        sample_to_shift[sid] = shift

    # ── Step 3: 应用移位 ─────────────────────────────────────────────────────────
    df_out = df.copy()
    changed = 0
    for sid, shift in sample_to_shift.items():
        if shift == 0:
            continue
        mask = df_out["Sample_ID"] == sid
        orig = df_out.loc[mask, RES_COLS].values.astype("float32")
        df_out.loc[mask, RES_COLS] = apply_cyclic_shift(orig, shift)
        changed += 1

    print(f"\n已对 {changed}/{n_ring} 个参与样本应用旋转（shift≠0）")

    # ── Step 4: 验证输出均匀性 ───────────────────────────────────────────────────
    after_hot = []
    for sid in ring_hot_ids:
        g = df_out[df_out["Sample_ID"] == sid]
        after_hot.append(int(g[RES_COLS].mean().argmax()))

    print(f"\n[改动后] AD1~AD6 热点分布（严格均匀，各约 {n_ring//6} 个）:")
    for i, cnt in enumerate(np.bincount(after_hot, minlength=6)):
        print(f"  AD{i+1}: {cnt:3d} 个样本")

    if n_ad7 > 0:
        print(f"\n  AD7 最热的 {n_ad7} 个样本未改动（AD1~AD6 残差列不变）")

    # ── 保存 ─────────────────────────────────────────────────────────────────────
    df_out.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n已保存: {OUTPUT_CSV}")
    print(f"行数={len(df_out)}, 列数={len(df_out.columns)}（与原始一致）")


if __name__ == "__main__":
    main()