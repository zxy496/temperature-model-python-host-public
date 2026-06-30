# -*- coding: utf-8 -*-
"""
AI面板温度预测效果验证脚本
对比AI预测值 vs 真实标签(119热电偶)
生成：折线对比图 + 散点图 + 误差分布图 + 统计指标
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import os

# ---------- 字体 ----------
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# ---------- 配置 ----------
DATA_DIR   = Path(r'F:/温度模型/0528验证数据')
OUTPUT_DIR = DATA_DIR / 'validation_results'
OUTPUT_DIR.mkdir(exist_ok=True)

# CSV文件 → 展示名称
FILES = {
    '正常锅正压传感器_周期1_TEMP.csv'              : '正常锅-正压传感器',
    '正常锅压在两个传感器中间盲区_周期1_TEMP.csv'  : '正常锅-传感器盲区',
    '微小鼓包正压传感器_周期1_TEMP.csv'            : '微小鼓包-正压传感器',
    '大鼓包正压传感器_周期1_TEMP.csv'              : '大鼓包-正压传感器',
    '大鼓包压在两个传感器中间盲区_周期1_TEMP.csv'  : '大鼓包-传感器盲区',
    '多鼓包压在传感器盲区_周期1_TEMP.csv'          : '多鼓包-传感器盲区',
    '中心鼓包偏锅摆放正压传感器_周期1_TEMP.csv'    : '中心鼓包偏锅-正压传感器',
    '中心鼓包锅偏锅摆放压在盲区_周期1_TEMP.csv'    : '中心鼓包偏锅-传感器盲区',
}

COL_LABEL = 21   # index 21: 119(C) 热电偶真实值
COL_PRED  = 52   # index 52: AI预测值（实测CSV共55列，AI预测值在第53列）
WARMUP_SKIP = 20 # 前20秒预热期跳过

# ---------- 统计指标 ----------
def calc_metrics(y_true, y_pred):
    err  = y_pred - y_true
    mae  = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err**2))
    me   = np.mean(err)         # 平均偏差（正=偏高，负=偏低）
    maxe = np.max(np.abs(err))  # 最大绝对误差
    r2   = 1 - np.sum((y_true - y_pred)**2) / np.sum((y_true - np.mean(y_true))**2)
    within1 = np.mean(np.abs(err) <= 1.0) * 100  # 误差≤1°C占比
    within2 = np.mean(np.abs(err) <= 2.0) * 100  # 误差≤2°C占比
    return dict(mae=mae, rmse=rmse, me=me, maxe=maxe, r2=r2,
                within1=within1, within2=within2, n=len(err))

# ---------- 读取单个CSV ----------
COL_POWER = 10   # index 10: 加热功率 (W)

def load_csv(fpath):
    df = pd.read_csv(fpath, encoding='gbk', header=0)
    label = pd.to_numeric(df.iloc[:, COL_LABEL], errors='coerce')
    pred  = pd.to_numeric(df.iloc[:, COL_PRED],  errors='coerce')
    power = pd.to_numeric(df.iloc[:, COL_POWER], errors='coerce')
    # 拼成DataFrame，过滤掉 pred==0 (预热期未输出) 和 NaN
    out = pd.DataFrame({'label': label, 'pred': pred, 'power': power})
    out = out[out['pred'] > 0].dropna(subset=['label', 'pred'])
    out['power'] = out['power'].fillna(0)
    out = out.iloc[WARMUP_SKIP:]   # 再跳过预热
    out = out.reset_index(drop=True)
    return out

# ========== 主流程 ==========
all_data = {}
all_metrics = {}

for fname, label in FILES.items():
    fpath = DATA_DIR / fname
    if not fpath.exists():
        print(f'[WARN] 文件不存在: {fpath}')
        continue
    df = load_csv(fpath)
    if len(df) < 5:
        print(f'[WARN] {label} 有效数据不足')
        continue
    all_data[label]    = df
    all_metrics[label] = calc_metrics(df['label'].values, df['pred'].values)
    print(f'[OK] {label}: {len(df)} 个有效点')

if not all_data:
    raise RuntimeError('没有可用数据')

# ============================================================
# 图1：三组数据的时序折线对比（3行1列）
# ============================================================
fig1, axes = plt.subplots(len(all_data), 1, figsize=(14, 4.5 * len(all_data)))
if len(all_data) == 1:
    axes = [axes]

# 颜色调色板：按场景名匹配，未命中时自动从列表循环取色
_COLOR_LIST = [
    '#2196F3', '#F44336', '#FF9800', '#4CAF50',
    '#9C27B0', '#00BCD4', '#FF5722', '#795548',
    '#607D8B', '#E91E63', '#8BC34A', '#FFC107',
]
_color_map_cache = {}
def get_color(name):
    if name not in _color_map_cache:
        idx = len(_color_map_cache) % len(_COLOR_LIST)
        _color_map_cache[name] = _COLOR_LIST[idx]
    return _color_map_cache[name]

for ax, (name, df) in zip(axes, all_data.items()):
    t = np.arange(len(df))
    m = all_metrics[name]
    c = get_color(name)

    # 左Y轴：温度
    ax.plot(t, df['label'], color='#333333', lw=1.5, label='真实温度 (热电偶119)')
    ax.plot(t, df['pred'],  color=c,         lw=1.5, label='AI 预测值', alpha=0.85)
    ax.fill_between(t, df['label'], df['pred'],
                    alpha=0.12, color=c, label='误差区间')
    ax.set_ylabel('温度 (°C)', color='#333333')
    ax.tick_params(axis='y', labelcolor='#333333')

    # 右Y轴：功率（阶梯线，半透明橙色填充）
    ax2 = ax.twinx()
    ax2.step(t, df['power'], color='#FF6F00', lw=1.0,
             alpha=0.6, where='post', label='加热功率 (W)')
    ax2.fill_between(t, 0, df['power'], step='post',
                     alpha=0.08, color='#FF6F00')
    ax2.set_ylabel('功率 (W)', color='#FF6F00')
    ax2.tick_params(axis='y', labelcolor='#FF6F00')
    # 功率轴上限留出空间避免遮挡温度曲线
    pmax = df['power'].max()
    ax2.set_ylim(0, pmax * 4 if pmax > 0 else 400)

    # 统计信息文字框
    info = (f"MAE={m['mae']:.2f}°C  RMSE={m['rmse']:.2f}°C\n"
            f"偏差={m['me']:+.2f}°C  MaxErr={m['maxe']:.2f}°C\n"
            f"R²={m['r2']:.4f}  ≤1°C:{m['within1']:.1f}%  ≤2°C:{m['within2']:.1f}%")
    ax.text(0.02, 0.97, info, transform=ax.transAxes,
            fontsize=9, va='top', ha='left',
            bbox=dict(boxstyle='round,pad=0.4', fc='white', alpha=0.8))

    ax.set_title(f'{name}  (N={m["n"]})', fontsize=12, fontweight='bold')
    ax.set_xlabel('时间 (s)')
    ax.grid(True, alpha=0.3)

    # 合并两个轴的图例到左上角
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=9)

fig1.suptitle('AI面板温度预测 — 时序对比', fontsize=14, fontweight='bold', y=1.01)
fig1.tight_layout()
out1 = OUTPUT_DIR / '01_timeseries_compare.png'
fig1.savefig(out1, dpi=150, bbox_inches='tight')
plt.close(fig1)
print(f'[已保存] {out1}')

# ============================================================
# 图2：散点图（预测值 vs 真实值）三组并排
# ============================================================
fig2, axes2 = plt.subplots(1, len(all_data), figsize=(5.5 * len(all_data), 5.5))
if len(all_data) == 1:
    axes2 = [axes2]

for ax, (name, df) in zip(axes2, all_data.items()):
    m  = all_metrics[name]
    c  = get_color(name)
    lo = min(df['label'].min(), df['pred'].min()) - 2
    hi = max(df['label'].max(), df['pred'].max()) + 2

    ax.scatter(df['label'], df['pred'], s=6, alpha=0.4, color=c)
    ax.plot([lo, hi], [lo, hi],       'k--', lw=1.2, label='理想线 y=x')
    ax.plot([lo, hi], [lo+2, hi+2],   '--', color='#FFAA00', lw=0.8, alpha=0.7, label='+2°C')
    ax.plot([lo, hi], [lo-2, hi-2],   '--', color='#FFAA00', lw=0.8, alpha=0.7, label='-2°C')

    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel('真实温度 (°C)'); ax.set_ylabel('AI预测温度 (°C)')
    ax.set_title(f'{name}\nR²={m["r2"]:.4f}  MAE={m["mae"]:.2f}°C', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

fig2.suptitle('AI面板温度预测 — 散点图', fontsize=13, fontweight='bold')
fig2.tight_layout()
out2 = OUTPUT_DIR / '02_scatter.png'
fig2.savefig(out2, dpi=150, bbox_inches='tight')
plt.close(fig2)
print(f'[已保存] {out2}')

# ============================================================
# 图3：误差分布直方图（三组叠加）
# ============================================================
fig3, axes3 = plt.subplots(1, len(all_data), figsize=(5 * len(all_data), 4.5))
if len(all_data) == 1:
    axes3 = [axes3]

for ax, (name, df) in zip(axes3, all_data.items()):
    m   = all_metrics[name]
    err = df['pred'].values - df['label'].values
    c   = get_color(name)

    ax.hist(err, bins=40, color=c, alpha=0.75, edgecolor='white', lw=0.4)
    ax.axvline(0,         color='black', lw=1.5, linestyle='--', label='零误差')
    ax.axvline(m['me'],   color='red',   lw=1.2, linestyle='-',  label=f'均值偏差 {m["me"]:+.2f}°C')
    ax.axvline( 2, color='orange', lw=0.8, linestyle=':', alpha=0.8)
    ax.axvline(-2, color='orange', lw=0.8, linestyle=':', alpha=0.8, label='±2°C线')

    ax.set_xlabel('预测误差 (°C)'); ax.set_ylabel('样本数')
    ax.set_title(f'{name}\nMAE={m["mae"]:.2f}°C  RMSE={m["rmse"]:.2f}°C', fontsize=11, fontweight='bold')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

fig3.suptitle('AI面板温度预测 — 误差分布', fontsize=13, fontweight='bold')
fig3.tight_layout()
out3 = OUTPUT_DIR / '03_error_dist.png'
fig3.savefig(out3, dpi=150, bbox_inches='tight')
plt.close(fig3)
print(f'[已保存] {out3}')

# ============================================================
# 图4：综合汇总表格图
# ============================================================
fig4, ax4 = plt.subplots(figsize=(10, 3))
ax4.axis('off')

col_headers = ['场景', 'N', 'MAE(°C)', 'RMSE(°C)', '偏差(°C)', '最大误差(°C)', 'R²', '≤1°C占比', '≤2°C占比']
table_data  = []
for name, m in all_metrics.items():
    table_data.append([
        name,
        str(m['n']),
        f"{m['mae']:.3f}",
        f"{m['rmse']:.3f}",
        f"{m['me']:+.3f}",
        f"{m['maxe']:.3f}",
        f"{m['r2']:.4f}",
        f"{m['within1']:.1f}%",
        f"{m['within2']:.1f}%",
    ])

tbl = ax4.table(cellText=table_data, colLabels=col_headers,
                loc='center', cellLoc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1.2, 2.0)

# 表头背景色
for j in range(len(col_headers)):
    tbl[(0, j)].set_facecolor('#2196F3')
    tbl[(0, j)].set_text_props(color='white', fontweight='bold')

# 数据行交替色
for i in range(1, len(table_data) + 1):
    bg = '#F5F5F5' if i % 2 == 0 else 'white'
    for j in range(len(col_headers)):
        tbl[(i, j)].set_facecolor(bg)

ax4.set_title('AI面板温度预测 — 误差统计汇总', fontsize=13, fontweight='bold', pad=20)
fig4.tight_layout()
out4 = OUTPUT_DIR / '04_metrics_table.png'
fig4.savefig(out4, dpi=150, bbox_inches='tight')
plt.close(fig4)
print(f'[已保存] {out4}')

# ============================================================
# 终端打印汇总
# ============================================================
print('\n' + '='*60)
print('  AI面板温度预测效果汇总')
print('='*60)
for name, m in all_metrics.items():
    print(f'\n【{name}】  N={m["n"]}')
    print(f'  MAE       = {m["mae"]:.3f} °C')
    print(f'  RMSE      = {m["rmse"]:.3f} °C')
    print(f'  均值偏差  = {m["me"]:+.3f} °C  (正=偏高 负=偏低)')
    print(f'  最大误差  = {m["maxe"]:.3f} °C')
    print(f'  R²        = {m["r2"]:.4f}')
    print(f'  ≤1°C占比  = {m["within1"]:.1f}%')
    print(f'  ≤2°C占比  = {m["within2"]:.1f}%')
print('\n' + '='*60)
print(f'所有图表已保存至: {OUTPUT_DIR}')