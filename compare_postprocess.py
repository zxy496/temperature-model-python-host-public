# -*- coding: utf-8 -*-
"""
compare_postprocess.py
─────────────────────────────────────────────────────
功能：对所有验证样本完整跑 AI 推理，再叠加后处理补偿，
      生成三张可视化图，直观对比两者差异。

输出（存入 OUT_DIR）：
  图1_MAE柱状对比.png   — 全样本 MAE：AI裸输出 vs 后处理后，颜色按类别
  图2_时序曲线.png      — 每个"有差异"样本的温度时序（真实/裸AI/后处理）
  图3_AD散点分布.png    — 高温段 ADmax vs ADmax_AD2nd 散点+触发区标注
─────────────────────────────────────────────────────
"""
import pandas as pd, numpy as np, joblib, json, os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

matplotlib.rcParams['font.family'] = 'Microsoft YaHei'
matplotlib.rcParams['axes.unicode_minus'] = False

# ═══════════════════════════════════════════════════════════════
# ① 路径配置
# ═══════════════════════════════════════════════════════════════
FEAT_CSV  = r'F:\温度模型\之前验证数据-副本\特征0528\features_v0528.csv'
EVAL_CSV  = r'F:\温度模型\之前验证数据-副本\特征0528\评价结果delete组\每个样本统计指标.csv'
MODEL_DIR = r'F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\模型实验0528-3'
OUT_DIR   = r'F:\温度模型\之前验证数据-副本\特征0528\评价结果delete组\AI_vs_后处理对比'
LOOK_BACK = 60

# ═══════════════════════════════════════════════════════════════
# ② 后处理参数（与 C 代码保持一致）
# ═══════════════════════════════════════════════════════════════
POST_HOT_AD   = 1400.0   # ADmax 高温阈值（AD原始值）
POST_GAP_AD   =  250.0   # ADmax_AD2nd 盲区阈值
POST_PRED_MIN =  200.0   # 预测值最低触发温度（℃）
POST_BOOST    =   80.0   # 最大补偿量（℃）

# ═══════════════════════════════════════════════════════════════
# ③ 样本分类（关键词 → 颜色, 是否期望触发, 类别标签）
# ═══════════════════════════════════════════════════════════════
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


# ═══════════════════════════════════════════════════════════════
# ④ 核心函数
# ═══════════════════════════════════════════════════════════════
def apply_postprocess(y_pred, ad2nd_arr, admax_arr):
    """三重条件触发后处理，返回修正值数组和触发掩码"""
    out = y_pred.copy()
    mask = (
        (admax_arr  > POST_HOT_AD)  &
        (ad2nd_arr  < POST_GAP_AD)  &
        (y_pred     > POST_PRED_MIN)
    )
    alpha = np.clip(1.0 - ad2nd_arr / POST_GAP_AD, 0.0, 1.0)
    out[mask] += alpha[mask] * POST_BOOST
    return out, mask


def load_model_and_scalers():
    try:
        from tensorflow.keras.models import load_model as keras_load
        model_files = [f for f in os.listdir(MODEL_DIR)
                       if f.endswith('.keras') or f.endswith('.h5')]
        if not model_files:
            raise FileNotFoundError('未找到 .keras/.h5 模型文件')
        model = keras_load(os.path.join(MODEL_DIR, model_files[0]))
        sx = joblib.load(os.path.join(MODEL_DIR, 'scaler_X.pkl'))
        sy = joblib.load(os.path.join(MODEL_DIR, 'scaler_Y.pkl'))
        with open(os.path.join(MODEL_DIR, 'model_hyperparameters.json'), 'r', encoding='utf-8') as f:
            cfg = json.load(f)
        print(f'[OK] 模型加载成功: {model_files[0]}')
        return model, sx, sy, cfg
    except Exception as e:
        print(f'[FATAL] 模型加载失败: {e}')
        sys.exit(1)


def predict_sample(model, sx, sy, feat_cols, sample_df):
    """对单个样本做滑窗推理，返回 (yp, yt, ad2nd, admax)"""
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
    """将连续帧索引合并为区间列表"""
    if len(indices) == 0:
        return []
    segs, s = [], int(indices[0])
    for i in range(1, len(indices)):
        if indices[i] != indices[i - 1] + 1:
            segs.append((s, int(indices[i - 1])))
            s = int(indices[i])
    segs.append((s, int(indices[-1])))
    return segs


# ═══════════════════════════════════════════════════════════════
# ⑤ 主流程
# ═══════════════════════════════════════════════════════════════
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f'\n{"="*70}')
    print(f'  AI裸输出 vs 后处理对比')
    print(f'  参数: HOT_AD>{POST_HOT_AD:.0f}  GAP<{POST_GAP_AD:.0f}  '
          f'PRED_MIN>{POST_PRED_MIN:.0f}  BOOST={POST_BOOST:.0f}')
    print(f'  输出目录: {OUT_DIR}')
    print(f'{"="*70}\n')

    # ── 加载数据 ──────────────────────────────────────────────
    df = pd.read_csv(FEAT_CSV, encoding='utf-8-sig')
    df.columns = [c.strip() for c in df.columns]
    eval_df   = pd.read_csv(EVAL_CSV, encoding='utf-8-sig')
    eval_set  = set(eval_df['Sample_ID'].tolist())

    model, sx, sy, cfg = load_model_and_scalers()
    feat_cols = cfg['feature_cols']

    # ── 逐样本推理 ────────────────────────────────────────────
    records = []
    header = (f'{"样本名":44s} {"类别":16s} {"期望触发":6s} '
              f'{"触发帧":16s} {"MAE裸AI":8s} {"MAE后处理":9s} {"ΔMAE":8s}  判断')
    print(header)
    print('─' * 120)

    for sid in sorted(df['Sample_ID'].unique()):
        if sid not in eval_set:
            continue
        sdf = df[df['Sample_ID'] == sid].copy().reset_index(drop=True)
        yp, yt, ad2nd, admax = predict_sample(model, sx, sy, feat_cols, sdf)
        if yp is None:
            continue

        yp_post, trig_mask = apply_postprocess(yp, ad2nd, admax)
        n_trig  = int(trig_mask.sum())
        n_total = len(yp)
        pct     = 100.0 * n_trig / max(n_total, 1)

        mae_raw  = float(np.mean(np.abs(yp      - yt)))
        mae_post = float(np.mean(np.abs(yp_post - yt)))
        delta    = mae_post - mae_raw

        color, want, cat = get_cat(sid)

        if n_trig == 0:
            verdict = '[OK 未触发]' if not want else '[漏检!]'
        else:
            verdict = ('[正确触发]' if want else '[误触发!]') + f' {delta:+.1f}℃'

        print(f'{sid[:42]:44s} {cat:16s} {"是" if want else "否":6s} '
              f'{n_trig:5d}/{n_total:4d}({pct:5.1f}%) '
              f'{mae_raw:7.1f}℃ {mae_post:8.1f}℃ {delta:+7.1f}℃  {verdict}')

        records.append(dict(
            sid=sid, cat=cat, want=want, color=color,
            n_trig=n_trig, n_total=n_total, pct=pct,
            mae_raw=mae_raw, mae_post=mae_post, delta=delta,
            verdict=verdict,
            yp=yp, yp_post=yp_post, yt=yt,
            trig_mask=trig_mask, ad2nd=ad2nd, admax=admax,
        ))

    print('─' * 120)
    mb_all = np.mean([r['mae_raw']  for r in records])
    ma_all = np.mean([r['mae_post'] for r in records])
    n_fp   = sum(1 for r in records if not r['want'] and r['n_trig'] > 0)
    n_fn   = sum(1 for r in records if     r['want'] and r['n_trig'] == 0)
    print(f'\n全局平均MAE:  裸AI={mb_all:.2f}℃  →  后处理={ma_all:.2f}℃  (Δ={ma_all-mb_all:+.2f}℃)')
    print(f'误触发样本数: {n_fp}   漏检样本数: {n_fn}\n')

    # ────────────────────────────────────────────────────────
    # 图1：全样本 MAE 柱状对比（裸AI vs 后处理）
    # ────────────────────────────────────────────────────────
    fig1, ax1 = plt.subplots(figsize=(max(24, len(records) * 0.55), 8))
    x  = np.arange(len(records))
    w  = 0.38
    colors = [r['color'] for r in records]

    # 裸AI：浅色
    ax1.bar(x - w / 2, [r['mae_raw']  for r in records],
            width=w, color=colors, alpha=0.35, label='裸AI输出')
    # 后处理：深色+黑边
    ax1.bar(x + w / 2, [r['mae_post'] for r in records],
            width=w, color=colors, alpha=0.90,
            edgecolor='black', linewidth=0.6, label='后处理后')

    for i, r in enumerate(records):
        # 触发帧百分比
        if r['n_trig'] > 0:
            ax1.text(x[i] + w / 2, r['mae_post'] + 1.5,
                     f"▲{r['pct']:.0f}%", ha='center', fontsize=6.5, fontweight='bold')
        # delta 标注
        if abs(r['delta']) > 0.5:
            clr = 'green' if r['delta'] < 0 else 'red'
            ax1.text(x[i] + w / 2,
                     max(r['mae_raw'], r['mae_post']) + 7,
                     f'{r["delta"]:+.0f}℃', ha='center', fontsize=7,
                     color=clr, fontweight='bold')
        # 误触发 / 漏检标记
        if not r['want'] and r['n_trig'] > 0:
            ax1.text(x[i], max(r['mae_raw'], r['mae_post']) + 18,
                     '⚠误触发', ha='center', fontsize=6.5, color='red')
        if r['want'] and r['n_trig'] == 0:
            ax1.text(x[i], r['mae_raw'] + 18,
                     '⚠漏检', ha='center', fontsize=6.5, color='purple')

    ax1.set_xticks(x)
    ax1.set_xticklabels([r['sid'][:26] for r in records],
                        rotation=42, ha='right', fontsize=7.5)
    ax1.set_ylabel('MAE (℃)', fontsize=12)
    max_mae = max(max(r['mae_raw'], r['mae_post']) for r in records)
    ax1.set_ylim(0, max_mae + 40)
    ax1.axhline(30, color='green',  ls='--', lw=1.2, alpha=0.6, label='30℃ 目标')
    ax1.axhline(60, color='orange', ls='--', lw=1.2, alpha=0.6, label='60℃ 警戒')
    ax1.set_title(
        f'AI裸输出 vs 后处理后 — MAE对比\n'
        f'HOT_AD>{POST_HOT_AD:.0f}  GAP<{POST_GAP_AD:.0f}  PRED_MIN>{POST_PRED_MIN:.0f}℃  BOOST={POST_BOOST:.0f}℃\n'
        f'全局MAE: 裸AI={mb_all:.1f}℃ → 后处理={ma_all:.1f}℃ ({ma_all-mb_all:+.1f}℃)'
        f'   误触发:{n_fp}个  漏检:{n_fn}个',
        fontsize=11, fontweight='bold')
    ax1.grid(axis='y', lw=0.4, alpha=0.5)

    # 图例
    cat_legend = {}
    for r in records:
        cat_legend.setdefault(r['cat'], r['color'])
    leg = [mpatches.Patch(color=c, label=l, alpha=0.8) for l, c in cat_legend.items()]
    leg += [mpatches.Patch(color='gray', alpha=0.35, label='裸AI（浅色）'),
            mpatches.Patch(color='gray', alpha=0.90, label='后处理（深色+黑框）')]
    ax1.legend(handles=leg, fontsize=8.5, loc='upper right', ncol=2)

    plt.tight_layout()
    out1 = os.path.join(OUT_DIR, '图1_MAE柱状对比.png')
    plt.savefig(out1, dpi=140, bbox_inches='tight')
    plt.close()
    print(f'图1已保存: {out1}')

    # ────────────────────────────────────────────────────────
    # 图2：全部样本时序曲线网格（裸AI灰虚线 / 后处理红线 / 真实黑线）
    # ────────────────────────────────────────────────────────
    # 只画"有差异"样本（触发了 OR 期望触发但漏检的）
    show = [r for r in records if r['n_trig'] > 0 or r['want']]
    if show:
        ncols = 2
        nrows = int(np.ceil(len(show) / ncols))
        fig2, axes2 = plt.subplots(nrows, ncols,
                                   figsize=(22, 4.5 * nrows), squeeze=False)
        for idx, r in enumerate(show):
            ax2 = axes2[idx // ncols][idx % ncols]
            t   = np.arange(len(r['yt']))
            ax2.plot(t, r['yt'],      color='black',   lw=2.0, label='真实温度')
            ax2.plot(t, r['yp'],      color='#aaaaaa', lw=1.4,
                     ls='--', label='裸AI预测')
            ax2.plot(t, r['yp_post'], color='#d62728', lw=1.5,
                     label='后处理补偿后')
            # 补偿区间橙色阴影
            for seg_s, seg_e in _find_segments(np.where(r['trig_mask'])[0]):
                ax2.axvspan(seg_s, seg_e + 1, alpha=0.18, color='orange')
            vc = 'green' if r['want'] == (r['n_trig'] > 0) else 'red'
            ax2.set_title(
                f'[{r["cat"]}]  {r["sid"][:50]}\n'
                f'MAE 裸AI={r["mae_raw"]:.1f}℃ → 后处理={r["mae_post"]:.1f}℃ '
                f'({r["delta"]:+.1f}℃)   触发={r["n_trig"]}/{r["n_total"]}({r["pct"]:.1f}%)  '
                f'{r["verdict"]}',
                fontsize=8, fontweight='bold', color=vc)
            ax2.set_ylabel('温度 (℃)', fontsize=8)
            ax2.grid(lw=0.4, alpha=0.5)
            ax2.legend(fontsize=8, loc='upper left')
        # 隐藏多余子图
        for idx in range(len(show), nrows * ncols):
            axes2[idx // ncols][idx % ncols].set_visible(False)
        axes2[min(nrows - 1, (len(show) - 1) // ncols)][0].set_xlabel('时间步', fontsize=9)
        plt.suptitle(
            f'时序对比：裸AI（灰虚线）vs 后处理补偿（红线）vs 真实（黑线）\n'
            f'橙色阴影=补偿触发区间  HOT_AD>{POST_HOT_AD:.0f}  GAP<{POST_GAP_AD:.0f}  BOOST={POST_BOOST:.0f}℃',
            fontsize=12, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        out2 = os.path.join(OUT_DIR, '图2_时序曲线.png')
        plt.savefig(out2, dpi=130, bbox_inches='tight')
        plt.close()
        print(f'图2已保存: {out2}')
    else:
        print('[INFO] 图2: 无触发或期望触发样本，跳过时序图')

    # ────────────────────────────────────────────────────────
    # 图3：高温段 ADmax vs ADmax_AD2nd 散点+触发区标注
    # ────────────────────────────────────────────────────────
    fig3, ax3 = plt.subplots(figsize=(14, 7))
    cat_colors = {}
    for r in records:
        cat_colors[r['cat']] = r['color']
        hot_mask = r['admax'] > POST_HOT_AD
        if hot_mask.sum() < 3:
            continue
        ax3.scatter(r['ad2nd'][hot_mask], r['admax'][hot_mask],
                    s=8, alpha=0.45, color=r['color'])

    y_top = max((r['admax'].max() for r in records if len(r['admax']) > 0), default=2500)
    y_top = max(y_top * 1.05, POST_HOT_AD * 1.2)
    ax3.axvline(POST_GAP_AD, color='red',  ls='--', lw=2.0,
                label=f'GAP 阈值={POST_GAP_AD:.0f} AD')
    ax3.axhline(POST_HOT_AD, color='navy', ls='--', lw=1.5,
                label=f'HOT_AD={POST_HOT_AD:.0f}')
    ax3.fill_betweenx([POST_HOT_AD, y_top], 0, POST_GAP_AD,
                      alpha=0.07, color='red', label='触发区（左上角）')
    ax3.set_xlim(left=0)
    ax3.set_ylim(bottom=POST_HOT_AD * 0.9, top=y_top)
    ax3.set_xlabel('ADmax_AD2nd（两热点AD差值）', fontsize=12)
    ax3.set_ylabel('ADmax（最大AD值）', fontsize=12)
    ax3.set_title('高温段散点分布（红色虚线左侧+深色区域=后处理触发区）',
                  fontsize=13, fontweight='bold')
    ax3.grid(lw=0.4, alpha=0.5)
    leg3 = [mpatches.Patch(color=c, label=l, alpha=0.8) for l, c in cat_colors.items()]
    leg3 += [mpatches.Patch(color='red', alpha=0.25,
                             label=f'触发区 (AD2nd<{POST_GAP_AD:.0f} & ADmax>{POST_HOT_AD:.0f})')]
    ax3.legend(handles=leg3, fontsize=9, loc='lower right')
    plt.tight_layout()
    out3 = os.path.join(OUT_DIR, '图3_AD散点分布.png')
    plt.savefig(out3, dpi=140, bbox_inches='tight')
    plt.close()
    print(f'图3已保存: {out3}')

    print(f'\n===== 全部完成，图片已存入: {OUT_DIR} =====\n')


if __name__ == '__main__':
    main()
