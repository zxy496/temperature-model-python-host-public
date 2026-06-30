# -*- coding: utf-8 -*-
"""
后处理验证脚本 v2
三重触发条件：ADmax>POST_HOT_AD  AND  ADmax_AD2nd<POST_GAP_AD  AND  pred>POST_PRED_MIN
逐样本报告：触发率 / 修正前后MAE / 是否误触发
"""
import pandas as pd, numpy as np, joblib, json, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import tensorflow as tf
from tensorflow.keras.models import load_model

matplotlib.rcParams['font.family'] = 'Microsoft YaHei'
matplotlib.rcParams['axes.unicode_minus'] = False

# ── 路径 ────────────────────────────────────────────────────────────────────
FEAT_CSV  = r'F:\温度模型\之前验证数据-副本\特征0528\features_v0528.csv'
EVAL_CSV  = r'F:\温度模型\之前验证数据-副本\特征0528\评价结果delete组\每个样本统计指标.csv'
MODEL_DIR = r'F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\模型实验0528-3'
OUT_DIR   = r'F:\温度模型\之前验证数据-副本\特征0528\评价结果delete组\后处理验证_HOT1400_GAP250_BOOST80'
LOOK_BACK = 60

# ── 后处理参数（与C++代码保持一致：HOT_AD=1400 GAP=250 BOOST=80）──────────────
POST_HOT_AD   = 1400.0
POST_GAP_AD   =  250.0
POST_PRED_MIN =  200.0
POST_BOOST    =   80.0

# ── 样本分类 (颜色, 期望触发?, 类别标签) ────────────────────────────────────
SAMPLE_CATS = {
    '大鼓包压在两个传感器中间盲区': ('#d62728', True,  '大鼓包双传感器盲区'),
    '大鼓包压在盲区':               ('#ff7f0e', True,  '大鼓包单传感器盲区'),
    '大鼓包摆放盲区实验2':          ('#d62728', True,  '大鼓包双传感器盲区'),
    '大鼓包盲区实验3':              ('#ff7f0e', False, '大鼓包盲区'),
    '中心鼓包锅偏锅摆放压在盲区':   ('#ff7f0e', False, '中心鼓包偏锅盲区'),
    '多鼓包压在传感器盲区':         ('#ff7f0e', False, '多鼓包盲区'),
    '多鼓包盲区摆放':               ('#ff7f0e', False, '多鼓包盲区'),
    '大鼓包正压传感器':             ('#1f77b4', False, '正压传感器'),
    '大鼓包模型正压传感器实验':     ('#1f77b4', False, '正压传感器'),
    '中心鼓包偏锅摆放正压传感器':   ('#1f77b4', False, '正压传感器'),
    '微小鼓包正压传感器':           ('#1f77b4', False, '正压传感器'),
    '大鼓包_':                      ('#2ca02c', False, '正常大鼓包'),
    '中型多鼓包':                   ('#2ca02c', False, '正常大鼓包'),
    '正常锅':                       ('#9467bd', False, '正常锅'),
}


def get_cat(sid):
    for kw, (color, want, label) in SAMPLE_CATS.items():
        if kw in sid:
            return color, want, label
    return '#888888', False, '其他'


def apply_postprocess(y_pred, ad2nd_arr, admax_arr):
    out = y_pred.copy()
    mask = (admax_arr > POST_HOT_AD) & (ad2nd_arr < POST_GAP_AD) & (y_pred > POST_PRED_MIN)
    alpha = np.clip(1.0 - ad2nd_arr / POST_GAP_AD, 0.0, 1.0)
    out[mask] += alpha[mask] * POST_BOOST
    return out, mask


def load_model_and_scalers():
    model_files = [f for f in os.listdir(MODEL_DIR) if f.endswith('.keras') or f.endswith('.h5')]
    model = load_model(os.path.join(MODEL_DIR, model_files[0]))
    sx = joblib.load(os.path.join(MODEL_DIR, 'scaler_X.pkl'))
    sy = joblib.load(os.path.join(MODEL_DIR, 'scaler_Y.pkl'))
    with open(os.path.join(MODEL_DIR, 'model_hyperparameters.json'), 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    return model, sx, sy, cfg


def predict_sample(model, sx, sy, feat_cols, sample_df):
    X = sample_df[feat_cols].values.astype(np.float32)
    y = sample_df['面板温度'].values.astype(np.float32)
    if len(X) <= LOOK_BACK:
        return None, None, None, None
    Xs, ys = [], []
    for i in range(len(X) - LOOK_BACK):
        Xs.append(X[i:i + LOOK_BACK])
        ys.append(y[i + LOOK_BACK])
    Xs = np.array(Xs, dtype=np.float32)
    ys = np.array(ys, dtype=np.float32)
    Xs_sc = sx.transform(Xs.reshape(-1, Xs.shape[-1])).reshape(Xs.shape)
    yp_raw = model.predict(Xs_sc, verbose=0)
    yp = sy.inverse_transform(yp_raw).reshape(-1)
    ad2nd = sample_df['ADmax_AD2nd'].values[LOOK_BACK:]
    admax = sample_df['ADmax'].values[LOOK_BACK:]
    return yp, ys, ad2nd, admax


def _find_segments(indices):
    if len(indices) == 0:
        return []
    segs, s = [], int(indices[0])
    for i in range(1, len(indices)):
        if indices[i] != indices[i-1] + 1:
            segs.append((s, int(indices[i-1])))
            s = int(indices[i])
    segs.append((s, int(indices[-1])))
    return segs


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(FEAT_CSV, encoding='utf-8-sig')
    df.columns = [c.strip() for c in df.columns]
    eval_df = pd.read_csv(EVAL_CSV, encoding='utf-8-sig')
    eval_samples = set(eval_df['Sample_ID'].tolist())

    model, sx, sy, cfg = load_model_and_scalers()
    feat_cols = cfg['feature_cols']

    records = []

    header = f'{"样本名":44s} {"类别":14s} {"期望触发":6s} {"触发帧":14s} {"MAE前":8s} {"MAE后":8s} {"ΔMAE":8s} 判断'
    print('\n' + header)
    print('─' * 125)

    for sid in sorted(df['Sample_ID'].unique()):
        if sid not in eval_samples:
            continue
        sdf = df[df['Sample_ID'] == sid].copy().reset_index(drop=True)
        yp, yt, ad2nd, admax = predict_sample(model, sx, sy, feat_cols, sdf)
        if yp is None:
            continue

        yp_post, trig_mask = apply_postprocess(yp, ad2nd, admax)
        n_trig  = int(trig_mask.sum())
        n_total = len(yp)
        pct     = 100.0 * n_trig / max(n_total, 1)

        mae_b = float(np.mean(np.abs(yp      - yt)))
        mae_a = float(np.mean(np.abs(yp_post - yt)))
        delta = mae_a - mae_b

        color, want, cat = get_cat(sid)

        if n_trig == 0:
            verdict = '[OK] 未触发(正确)' if not want else '[漏检]'
        else:
            verdict = ('[正确触发]' if want else '[误触发]') + f' {delta:+.1f}C'

        print(f'{sid[:42]:44s} {cat:14s} {"是" if want else "否":6s} '
              f'{n_trig:4d}/{n_total:4d}({pct:5.1f}%) '
              f'{mae_b:7.1f}℃ {mae_a:7.1f}℃ {delta:+7.1f}℃  {verdict}')

        records.append(dict(sid=sid, cat=cat, want=want, color=color,
                            n_trig=n_trig, n_total=n_total, pct=pct,
                            mae_b=mae_b, mae_a=mae_a, delta=delta,
                            verdict=verdict, yp=yp, yp_post=yp_post,
                            yt=yt, trig_mask=trig_mask))

    print('─' * 125)
    mb = np.mean([r['mae_b'] for r in records])
    ma = np.mean([r['mae_a'] for r in records])
    print(f'\n全局平均MAE: {mb:.2f}℃ → {ma:.2f}℃  (Δ={ma-mb:+.2f}℃)\n')

    # ── 图1：MAE前后对比柱状图 ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(22, 7))
    x = np.arange(len(records))
    w = 0.35
    colors = [r['color'] for r in records]

    ax.bar(x - w/2, [r['mae_b'] for r in records],
           width=w, color=colors, alpha=0.4, label='修正前')
    bars_a = ax.bar(x + w/2, [r['mae_a'] for r in records],
                    width=w, color=colors, alpha=0.9,
                    edgecolor='black', linewidth=0.5, label='修正后')

    for i, r in enumerate(records):
        # 触发帧百分比标注
        if r['n_trig'] > 0:
            ax.text(x[i] + w/2, r['mae_a'] + 1.5,
                    f"▲{r['pct']:.0f}%", ha='center', fontsize=7, fontweight='bold')
        # delta变化标注
        if abs(r['delta']) > 0.5:
            clr = 'green' if r['delta'] < 0 else 'red'
            ax.text(x[i] + w/2, max(r['mae_b'], r['mae_a']) + 6,
                    f'{r["delta"]:+.0f}℃', ha='center', fontsize=7, color=clr, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels([r['sid'][:22] for r in records],
                       rotation=42, ha='right', fontsize=8)
    ax.set_ylabel('MAE (℃)', fontsize=11)
    ax.axhline(30, color='green',  ls='--', lw=1.2, alpha=0.6, label='30℃ 目标')
    ax.axhline(60, color='orange', ls='--', lw=1.2, alpha=0.6, label='60℃ 警戒')
    ax.set_title(
        f'后处理验证 | HOT_AD>{POST_HOT_AD:.0f}  GAP<{POST_GAP_AD:.0f}  PRED_MIN>{POST_PRED_MIN:.0f}℃  BOOST={POST_BOOST:.0f}℃',
        fontsize=12, fontweight='bold')
    ax.grid(axis='y', lw=0.4, alpha=0.5)

    cat_legend = {}
    for r in records:
        cat_legend.setdefault(r['cat'], r['color'])
    handles = [mpatches.Patch(color=c, label=l, alpha=0.8) for l, c in cat_legend.items()]
    handles += [mpatches.Patch(color='gray', alpha=0.4, label='修正前（浅）'),
                mpatches.Patch(color='gray', alpha=0.9, label='修正后（深/黑框）')]
    ax.legend(handles=handles, fontsize=8, loc='upper right', ncol=2)

    plt.tight_layout()
    out1 = os.path.join(OUT_DIR, f'MAE对比_gap{int(POST_GAP_AD)}_boost{int(POST_BOOST)}.png')
    plt.savefig(out1, dpi=130, bbox_inches='tight')
    plt.close()
    print(f'图1已保存: {out1}')

    # ── 图2：触发样本时序曲线 ─────────────────────────────────────────────────
    triggered = [r for r in records if r['n_trig'] > 0]
    if not triggered:
        print('无任何样本触发后处理。')
        return

    fig2, axes = plt.subplots(len(triggered), 1,
                               figsize=(18, 5 * len(triggered)), squeeze=False)
    for ax2, r in zip(axes[:, 0], triggered):
        t = np.arange(len(r['yt']))
        ax2.plot(t, r['yt'],      color='black',   lw=2,   label='真实面板温度')
        ax2.plot(t, r['yp'],      color='#aaaaaa', lw=1.5, ls='--', label='AI预测 修正前')
        ax2.plot(t, r['yp_post'], color='#d62728', lw=1.5,         label='AI预测 修正后')
        # 触发区间阴影
        for seg_s, seg_e in _find_segments(np.where(r['trig_mask'])[0]):
            ax2.axvspan(seg_s, seg_e + 1, alpha=0.15, color='orange', label='_')
        ax2.set_title(
            f'[{r["cat"]}]  {r["sid"][:50]}\n'
            f'MAE: {r["mae_b"]:.1f}→{r["mae_a"]:.1f}℃ ({r["delta"]:+.1f}℃) | '
            f'触发={r["n_trig"]}/{r["n_total"]} ({r["pct"]:.1f}%)',
            fontsize=9, fontweight='bold')
        ax2.set_ylabel('温度 (℃)', fontsize=9)
        ax2.grid(lw=0.4, alpha=0.5)
        ax2.legend(fontsize=9, loc='upper left')
    axes[-1, 0].set_xlabel('时间步', fontsize=10)
    plt.suptitle('触发样本时序对比（橙色=触发区间）', fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out2 = os.path.join(OUT_DIR, '触发样本时序曲线.png')
    plt.savefig(out2, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'图2已保存: {out2}')


if __name__ == '__main__':
    main()


import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import os, sys, json, joblib

matplotlib.rcParams['font.family'] = 'Microsoft YaHei'
matplotlib.rcParams['axes.unicode_minus'] = False

# ── 路径配置 ────────────────────────────────────────────────────────────────
FEAT_CSV  = r'F:\温度模型\之前验证数据-副本\特征0528\features_v0528.csv'
EVAL_CSV  = r'F:\温度模型\之前验证数据-副本\特征0528\评价结果delete组\每个样本统计指标.csv'
MODEL_DIR = r'F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\模型实验0528-3'
OUT_DIR   = r'F:\温度模型\之前验证数据-副本\特征0528\评价结果delete组\后处理验证'
LOOK_BACK = 60

# ── 后处理参数（待调参） ──────────────────────────────────────────────────────
GAP_THRESH    = 30.0   # ADmax_AD2nd < 此值触发（AD原始值，不是温度）
HOT_AD_THRESH = 1000.0   # ADmax > 此值才算高温（避免室温时误触发）
BOOST         = 80.0    # 基础补偿量（℃）

# ── 样本分类标签（用于着色和分析）────────────────────────────────────────────
# 格式：{Sample_ID前缀关键词: (颜色, 类别)}
SAMPLE_CATS = {
    '大鼓包压在两个传感器中间盲区': ('#d62728', '双传感器中间盲区'),
    '大鼓包压在盲区':               ('#ff7f0e', '单传感器盲区'),
    '大鼓包摆放盲区实验2':          ('#d62728', '双传感器中间盲区'),
    '中心鼓包锅偏锅摆放压在盲区':   ('#ff7f0e', '单传感器盲区'),
    '多鼓包压在传感器盲区':         ('#ff7f0e', '单传感器盲区'),
    '多鼓包盲区摆放':               ('#ff7f0e', '单传感器盲区'),
    '大鼓包盲区实验3':              ('#ff7f0e', '单传感器盲区'),
    '大鼓包正压传感器':             ('#1f77b4', '正压传感器'),
    '大鼓包模型正压传感器实验':      ('#1f77b4', '正压传感器'),
    '中心鼓包偏锅摆放正压传感器':   ('#1f77b4', '正压传感器'),
    '微小鼓包正压传感器':           ('#1f77b4', '正压传感器'),
    '大鼓包_':                      ('#2ca02c', '正常大鼓包'),
    '中型多鼓包':                   ('#2ca02c', '正常大鼓包'),
    '正常锅':                       ('#9467bd', '正常锅'),
}


def get_cat(sample_id):
    for kw, (color, cat) in SAMPLE_CATS.items():
        if kw in sample_id:
            return color, cat
    return '#888888', '其他'


def apply_postprocess(pred, admax_ad2nd, admax):
    """逐点应用后处理，返回修正后的预测值数组"""
    pred_out = pred.copy()
    mask = (admax_ad2nd < GAP_THRESH) & (admax > HOT_AD_THRESH)
    alpha = np.clip(1.0 - admax_ad2nd / GAP_THRESH, 0.0, 1.0)
    pred_out[mask] = pred[mask] + alpha[mask] * BOOST
    return pred_out


def load_model_and_scalers():
    try:
        import tensorflow as tf
        from tensorflow.keras.models import load_model
        model_files = [f for f in os.listdir(MODEL_DIR)
                       if f.endswith('.keras') or f.endswith('.h5')]
        if not model_files:
            return None, None, None
        model = load_model(os.path.join(MODEL_DIR, model_files[0]))
        sx = joblib.load(os.path.join(MODEL_DIR, 'scaler_X.pkl'))
        sy = joblib.load(os.path.join(MODEL_DIR, 'scaler_Y.pkl'))
        cfg_path = os.path.join(MODEL_DIR, 'model_hyperparameters.json')
        with open(cfg_path, 'r', encoding='utf-8') as f:
            cfg = json.load(f)
        return model, sx, sy, cfg
    except Exception as e:
        print(f'[WARN] 模型加载失败：{e}')
        return None, None, None, None


def predict_sample(model, sx, sy, cfg, sample_df):
    feat_cols = cfg['feature_cols']
    X_raw = sample_df[feat_cols].values.astype(np.float32)
    y_raw = sample_df[['面板温度']].values.astype(np.float32)
    if len(X_raw) <= LOOK_BACK:
        return None, None, None
    Xs, ys = [], []
    for i in range(len(X_raw) - LOOK_BACK):
        ti = i + LOOK_BACK
        Xs.append(X_raw[i:ti])
        ys.append(y_raw[ti])
    Xs = np.array(Xs, dtype=np.float32)
    ys = np.array(ys, dtype=np.float32)
    Xs_sc = sx.transform(Xs.reshape(-1, Xs.shape[-1])).reshape(Xs.shape)
    y_pred_sc = model.predict(Xs_sc, verbose=0)
    y_pred = sy.inverse_transform(y_pred_sc).reshape(-1)
    y_true = sy.inverse_transform(sy.transform(ys)).reshape(-1)
    # 对应帧的 ADmax_AD2nd 和 ADmax
    ad2nd = sample_df['ADmax_AD2nd'].values[LOOK_BACK:]
    admax = sample_df['ADmax'].values[LOOK_BACK:]
    return y_pred, y_true, ad2nd, admax


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. 加载特征数据
    df = pd.read_csv(FEAT_CSV, encoding='utf-8-sig')
    df.columns = [c.strip() for c in df.columns]
    eval_df = pd.read_csv(EVAL_CSV, encoding='utf-8-sig')
    eval_samples = set(eval_df['Sample_ID'].tolist())

    # 2. 加载模型
    result = load_model_and_scalers()
    if result[0] is None:
        print('[FATAL] 无法加载模型，退出')
        return
    model, sx, sy, cfg = result

    # 3. 逐样本推理 + 后处理对比
    rows_before, rows_after = [], []

    for sid in sorted(df['Sample_ID'].unique()):
        if sid not in eval_samples:
            continue
        sdf = df[df['Sample_ID'] == sid].copy().reset_index(drop=True)
        y_pred, y_true, ad2nd, admax = predict_sample(model, sx, sy, cfg, sdf)
        if y_pred is None:
            continue

        y_post = apply_postprocess(y_pred, ad2nd, admax)

        mae_before = np.mean(np.abs(y_pred - y_true))
        mae_after  = np.mean(np.abs(y_post - y_true))
        color, cat = get_cat(sid)

        rows_before.append({'Sample_ID': sid, 'MAE': mae_before, 'cat': cat, 'color': color})
        rows_after.append( {'Sample_ID': sid, 'MAE': mae_after,  'cat': cat, 'color': color})

        # 触发率统计
        n_trigger = int(np.sum((ad2nd < GAP_THRESH) & (admax > HOT_AD_THRESH)))
        n_total   = len(ad2nd)
        print(f'{sid[:40]:42s} | {cat:12s} | MAE前={mae_before:6.1f} → MAE后={mae_after:6.1f}'
              f' | Δ={mae_after-mae_before:+6.1f} | 触发={n_trigger}/{n_total}'
              f' ({100*n_trigger/max(n_total,1):.0f}%)')

    # 4. 绘制前后MAE对比图
    bef = pd.DataFrame(rows_before)
    aft = pd.DataFrame(rows_after)

    fig, axes = plt.subplots(1, 2, figsize=(20, 8), sharey=False)

    cats_order = sorted(bef['cat'].unique())
    cat_colors = {r['cat']: r['color'] for _, r in bef.iterrows()}

    for ax, data, title in zip(axes, [bef, aft], ['修正前 MAE', f'修正后 MAE (gap<{GAP_THRESH}, boost={BOOST}℃)']):
        x = np.arange(len(data))
        colors = [cat_colors.get(c, '#888') for c in data['cat']]
        bars = ax.bar(x, data['MAE'], color=colors, alpha=0.8, edgecolor='white', linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([s[:20] for s in data['Sample_ID']], rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('MAE (℃)', fontsize=11)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.axhline(30, color='green',  ls='--', lw=1, alpha=0.6, label='30℃目标线')
        ax.axhline(60, color='orange', ls='--', lw=1, alpha=0.6, label='60℃警戒线')
        ax.grid(axis='y', lw=0.4, alpha=0.5)
        # 添加数值标签
        for bar, val in zip(bars, data['MAE']):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{val:.0f}', ha='center', va='bottom', fontsize=7)
        # 图例（按类别）
        from matplotlib.patches import Patch
        handles = [Patch(color=cat_colors[c], label=c) for c in cats_order if c in cat_colors]
        ax.legend(handles=handles, fontsize=8, loc='upper right')

    plt.suptitle(f'后处理效果对比（GAP<{GAP_THRESH} AD且ADmax>{HOT_AD_THRESH} AD → +alpha×{BOOST}℃）',
                 fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(OUT_DIR, f'后处理对比_gap{int(GAP_THRESH)}_boost{int(BOOST)}.png')
    plt.savefig(out_path, dpi=130, bbox_inches='tight')
    plt.close()
    print(f'\n图片已保存：{out_path}')

    # 5. 打印汇总
    print('\n===== 汇总 =====')
    print(f'平均MAE 修正前：{bef["MAE"].mean():.2f}℃')
    print(f'平均MAE 修正后：{aft["MAE"].mean():.2f}℃')
    print(f'改善 Δ：{aft["MAE"].mean()-bef["MAE"].mean():+.2f}℃')

    # 6. ADmax_AD2nd 分布散点图（高温段）
    fig2, ax2 = plt.subplots(figsize=(14, 6))
    for sid in sorted(df['Sample_ID'].unique()):
        if sid not in eval_samples:
            continue
        sdf = df[(df['Sample_ID'] == sid) & (df['ADmax'] > HOT_AD_THRESH)]
        if len(sdf) < 5:
            continue
        color, cat = get_cat(sid)
        ax2.scatter(sdf['ADmax_AD2nd'], sdf['ADmax'], s=6, alpha=0.4,
                    color=color, label=sid[:20])
    ax2.axvline(GAP_THRESH, color='red', ls='--', lw=1.5,
                label=f'GAP阈值={GAP_THRESH}')
    ax2.set_xlabel('ADmax_AD2nd（AD差值）', fontsize=11)
    ax2.set_ylabel('ADmax（AD值）', fontsize=11)
    ax2.set_title('各样本 ADmax vs ADmax_AD2nd 分布（高温段）', fontsize=12, fontweight='bold')
    ax2.grid(lw=0.4, alpha=0.5)
    # 简化图例
    from matplotlib.patches import Patch
    handles2 = [Patch(color=cat_colors[c], label=c, alpha=0.7)
                for c in cats_order if c in cat_colors]
    ax2.legend(handles=handles2, fontsize=9)
    dist_path = os.path.join(OUT_DIR, 'ADmax_AD2nd分布图.png')
    plt.savefig(dist_path, dpi=130, bbox_inches='tight')
    plt.close()
    print(f'分布图已保存：{dist_path}')


if __name__ == '__main__':
    main()

