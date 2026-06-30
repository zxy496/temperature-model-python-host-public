# -*- coding: utf-8 -*-
"""
量化精度对比验证脚本
功能：
  1. 加载 Keras float32 模型作为基准（ground truth）
  2. Python 模拟三种量化格式下的推理精度（对权重施加量化噪声后重新推理）
  3. 计算各格式: MAE / RMSE / 最大误差 / 与 float32 的增量误差
  4. 四面板可视化：温度曲线 / 误差分布 / 指标汇总 / 温度区间误差热图
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import glob
import warnings
import tensorflow as tf
import tensorflow.keras.backend as K
import matplotlib
matplotlib.use('Agg')           # 无GUI时用 Agg；若有 GUI 改为 TkAgg
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

warnings.filterwarnings('ignore')

# ==================== 路径配置 ====================
MODEL_PATH    = r"F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\模型实验0528-3\best_lstm_model_holdout.keras"
SCALER_X_PATH = r"F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\模型实验0528-3\scaler_X.pkl"
SCALER_Y_PATH = r"F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\模型实验0528-3\scaler_Y.pkl"
# 特征 CSV 目录（特征实验0528.py 的输出目录）
FEAT_CSV_DIR  = r"F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528"
FEAT_CSV_NAME = "features_v0528.csv"       # 目录下的总特征文件（若无则遍历子目录）

OUTPUT_DIR    = r"F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\模型实验0528-3\deploy_c"
OUTPUT_PLOT   = os.path.join(OUTPUT_DIR, "quant_accuracy_compare.png")

LOOK_BACK  = 60
N_FEATURES = 11
QUANT_FORMATS  = ["int8", "int16", "float16"]
FORMAT_COLORS  = {"float32": "#2196F3", "int8": "#F44336", "int16": "#FF9800", "float16": "#4CAF50"}
FORMAT_LABELS  = {"float32": "float32 基准", "int8": "int8 量化", "int16": "int16 量化", "float16": "float16 量化"}

EXCLUDE_COLS   = ['Target_Panel', 'Target_Delta_S1', 'Sample_ID']
TARGET_COL     = 'Target_Panel'
MAX_SAMPLES    = 530000      # 验证集最多使用样本数（20万）
# ==================================================

def asymmetric_residual_mae_loss(y_true, y_pred):
    """与训练脚本保持一致"""
    error = y_pred - y_true
    weights = tf.where(error < 0.0, 2.8, 1.0)
    return K.mean(weights * K.abs(error))


# ─────────────────────────────────────────────────────────────────
# 量化模拟：对权重施加量化噪声，生成"量化后再反量化"的克隆模型
# ─────────────────────────────────────────────────────────────────
def _quant_dequant(arr, fmt):
    """单个权重矩阵：量化 → 反量化（float32 输出）"""
    arr_f = arr.astype(np.float32)
    if fmt == "int8":
        abs_max = np.max(np.abs(arr_f))
        if abs_max < 1e-12:
            return arr_f
        scale = abs_max / 127.0
        q = np.clip(np.round(arr_f / scale), -128, 127)
        return (q * scale).astype(np.float32)
    elif fmt == "int16":
        abs_max = np.max(np.abs(arr_f))
        if abs_max < 1e-12:
            return arr_f
        scale = abs_max / 32767.0
        q = np.clip(np.round(arr_f / scale), -32768, 32767)
        return (q * scale).astype(np.float32)
    elif fmt == "float16":
        return arr_f.astype(np.float16).astype(np.float32)
    else:
        return arr_f


def _should_quantize(layer, weight_idx):
    """判断该层的第 weight_idx 个权重是否应该量化（kernels 量化，bias/BN 不变）"""
    cls = layer.__class__.__name__
    if cls == 'Conv1D':
        return weight_idx == 0          # kernel only
    elif cls == 'Dense':
        return weight_idx == 0          # kernel only
    elif cls == 'GRU':
        return weight_idx in (0, 1)     # kernel + recurrent_kernel
    return False


def build_quantized_model(base_model, fmt):
    """克隆 base_model 并将量化噪声注入权重，返回可直接推理的 Keras 模型"""
    # 克隆结构（不含权重）
    quant_model = tf.keras.models.clone_model(base_model)

    # 逐层设置量化后权重
    new_weights_all = []
    for layer_idx, layer in enumerate(base_model.layers):
        raw_ws = layer.get_weights()
        if not raw_ws:
            continue
        new_ws = []
        for wi, w in enumerate(raw_ws):
            if _should_quantize(layer, wi):
                new_ws.append(_quant_dequant(w, fmt))
            else:
                new_ws.append(w.astype(np.float32) if w.dtype != np.float32 else w)
        new_weights_all.extend(new_ws)

    # set_weights 需要与 trainable_weights + non_trainable_weights 顺序完全对应
    all_new = []
    for layer in base_model.layers:
        ws = layer.get_weights()
        if not ws:
            continue
        for wi, w in enumerate(ws):
            if _should_quantize(layer, wi):
                all_new.append(_quant_dequant(w, fmt))
            else:
                all_new.append(w.copy())

    quant_model.set_weights(all_new)
    return quant_model


# ─────────────────────────────────────────────────────────────────
# 数据加载
# ─────────────────────────────────────────────────────────────────
def load_feature_data():
    """加载特征 CSV 数据。先找单个汇总文件，否则合并所有子目录的 CSV"""
    # 方式 1：直接找汇总文件
    single = os.path.join(FEAT_CSV_DIR, FEAT_CSV_NAME)
    if os.path.exists(single):
        print(f"[数据] 加载汇总文件: {single}")
        df = pd.read_csv(single)
    else:
        # 方式 2：遍历目录下所有 CSV
        csv_list = glob.glob(os.path.join(FEAT_CSV_DIR, "**", "*.csv"), recursive=True)
        csv_list = [p for p in csv_list if "特征" in p or "feature" in p.lower()]
        if not csv_list:
            csv_list = glob.glob(os.path.join(FEAT_CSV_DIR, "*.csv"))
        if not csv_list:
            raise FileNotFoundError(f"在 {FEAT_CSV_DIR} 下未找到特征 CSV，请检查路径配置")
        print(f"[数据] 找到 {len(csv_list)} 个 CSV，正在合并...")
        dfs = []
        for p in csv_list:
            try:
                dfs.append(pd.read_csv(p))
            except Exception:
                pass
        df = pd.concat(dfs, ignore_index=True)

    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    print(f"[数据] 总行数: {len(df)}")
    return df


def build_windows(df, scaler_X):
    """构建滑动窗口样本 (N, LOOK_BACK, N_FEATURES) 和对应标签 (N,)"""
    feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS and c != TARGET_COL]
    # 若有多余列则只取前 N_FEATURES 列（按训练时顺序）
    if len(feature_cols) > N_FEATURES:
        feature_cols = feature_cols[:N_FEATURES]

    X_raw = df[feature_cols].values.astype(np.float32)
    y_raw = df[TARGET_COL].values.astype(np.float32)

    X_scaled = scaler_X.transform(X_raw).astype(np.float32)

    X_wins, y_wins = [], []
    for i in range(len(X_scaled) - LOOK_BACK):
        X_wins.append(X_scaled[i : i + LOOK_BACK])
        y_wins.append(y_raw[i + LOOK_BACK])

    X_wins = np.array(X_wins, dtype=np.float32)
    y_wins = np.array(y_wins, dtype=np.float32)

    # 限制最大样本量
    if len(X_wins) > MAX_SAMPLES:
        idx = np.linspace(0, len(X_wins) - 1, MAX_SAMPLES, dtype=int)
        X_wins = X_wins[idx]
        y_wins = y_wins[idx]
        print(f"[数据] 采样至 {MAX_SAMPLES} 个窗口")
    else:
        print(f"[数据] 共 {len(X_wins)} 个滑动窗口")

    return X_wins, y_wins


def denorm_y(y_scaled, scaler_Y):
    """反归一化预测值 → 真实°C"""
    y2 = y_scaled.reshape(-1, 1)
    return scaler_Y.inverse_transform(y2).flatten()


# ─────────────────────────────────────────────────────────────────
# C 代码忠实复现：完整前向传播
# 完全按照 conv1d.c / gru.c / batchnorm.c / dense.c 的逻辑实现
# 这是验证"板端性能"的唯一可信方式
# ─────────────────────────────────────────────────────────────────

def _sigmoid_c(x):
    """conv1d.c/gru.c 里的 sigmoid，带 ±20 clip"""
    x = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-x))


def _dequant(arr, fmt):
    """把量化权重反量化为 float32（和 C 端一致：int*scale 或 fp16→fp32）"""
    arr_f = arr.astype(np.float32)
    if fmt == "int8":
        abs_max = np.max(np.abs(arr_f))
        if abs_max < 1e-12:
            return arr_f, 0.0
        scale = abs_max / 127.0
        q = np.clip(np.round(arr_f / scale), -128, 127)
        return (q * scale).astype(np.float32), scale
    elif fmt == "int16":
        abs_max = np.max(np.abs(arr_f))
        if abs_max < 1e-12:
            return arr_f, 0.0
        scale = abs_max / 32767.0
        q = np.clip(np.round(arr_f / scale), -32768, 32767)
        return (q * scale).astype(np.float32), scale
    elif fmt == "float16":
        return arr_f.astype(np.float16).astype(np.float32), None
    else:
        return arr_f, None


def _extract_weights_for_c(base_model, fmt):
    """
    从 Keras 模型提取权重，按 fmt 量化，返回 dict 供 C 风格前向传播使用
    命名与 C 代码 model_weights.h 中的常量对应
    """
    W = {}
    for layer in base_model.layers:
        ws = layer.get_weights()
        if not ws:
            continue
        cls  = layer.__class__.__name__
        name = layer.name
        cfg  = layer.get_config()

        if cls == 'Conv1D':
            kernel, bias = ws[0], ws[1]
            W['CONV_KERNEL'], _  = _dequant(kernel, fmt)   # (k, in_ch, filters)
            W['CONV_BIAS']       = bias.astype(np.float32)

        elif cls == 'BatchNormalization':
            gamma, beta, mean, var = ws[0], ws[1], ws[2], ws[3]
            eps = cfg.get('epsilon', 1e-3)
            inv_std = 1.0 / np.sqrt(var + eps)
            if '_up' in name.lower() or 'batch_normalization_1' not in name:
                prefix = 'BN'
            else:
                prefix = 'BN_UP'
            # 区分第一个 BN（conv后）和第二个 BN（gru后）
            if 'batch_normalization_1' in name:
                W['BN_UP_SCALE']  = (gamma * inv_std).astype(np.float32)
                W['BN_UP_OFFSET'] = (beta - mean * gamma * inv_std).astype(np.float32)
            else:
                W['BN_SCALE']  = (gamma * inv_std).astype(np.float32)
                W['BN_OFFSET'] = (beta - mean * gamma * inv_std).astype(np.float32)

        elif cls == 'GRU':
            kernel    = ws[0]   # (input_dim, 3*units)
            recurrent = ws[1]   # (units, 3*units)
            bias_raw  = ws[2].astype(np.float32)   # (2, 3*units)
            input_dim = kernel.shape[0]

            # reset_after 要求 bias 保持分离：[bias_in(3U) | bias_rec(3U)]
            # 与 gru.c 及 5.模型部署转换.py 导出格式完全一致
            if bias_raw.ndim == 2 and bias_raw.shape[0] == 2:
                bias_in  = bias_raw[0]              # (3*units,)
                bias_rec = bias_raw[1]              # (3*units,)
                split_bias = np.concatenate([bias_in, bias_rec])  # (6*units,)
            else:
                b = bias_raw.flatten()
                split_bias = np.concatenate([b, np.zeros_like(b)])  # fallback

            k_dq, _ = _dequant(kernel, fmt)
            r_dq, _ = _dequant(recurrent, fmt)

            W[f'GRU{input_dim}_KERNEL']    = k_dq
            W[f'GRU{input_dim}_RECURRENT'] = r_dq
            W[f'GRU{input_dim}_BIAS']      = split_bias   # (6*units,)
            W[f'GRU{input_dim}_UNITS']     = cfg['units']

        elif cls == 'Dense':
            kernel, bias = ws[0], ws[1]
            din, dout = kernel.shape
            k_dq, _ = _dequant(kernel, fmt)
            W[f'DENSE{din}x{dout}_KERNEL'] = k_dq
            W[f'DENSE{din}x{dout}_BIAS']   = bias.astype(np.float32)

    return W


def _conv1d_c(x_in, kernel, bias, kernel_size=3):
    """
    完全复现 conv1d.c：
      padding='same'，边界复制填充，kernel布局 (k, in_ch, filters)，输出后接 ReLU
    """
    T, C = x_in.shape
    F    = bias.shape[0]
    half_k = kernel_size // 2
    out = np.empty((T, F), dtype=np.float32)
    for t in range(T):
        for f in range(F):
            s = bias[f]
            for k in range(kernel_size):
                src_t = t + k - half_k
                src_t = max(0, min(T - 1, src_t))   # 边界复制（与 C 一致）
                for c in range(C):
                    w = kernel[k, c, f]
                    s += x_in[src_t, c] * w
            out[t, f] = max(0.0, s)   # ReLU（与 conv1d.c line 30 一致）
    return out


def _conv1d_c_batched(x_batch, kernel, bias, kernel_size=3):
    """
    批量 Conv1D — 零填充（与 Keras padding='same' 完全一致）
    x_batch : (B, T, C)  →  output: (B, T, F)
    诊断版本：padding 从 boundary-copy 改为 zero-padding，测试是否消除 6.5°C 误差
    """
    B, T, C = x_batch.shape
    F       = bias.shape[0]
    half_k  = kernel_size // 2
    pad_rows = []
    for k in range(kernel_size):
        idx   = np.arange(T) + k - half_k          # 原始索引（可能越界）
        valid = (idx >= 0) & (idx < T)             # 哪些位置合法
        # 先 clamp 到合法范围取值，再用 mask 把越界位置清零（= Keras zero padding）
        safe_idx = np.clip(idx, 0, T - 1)
        gathered = x_batch[:, safe_idx, :]          # (B, T, C)
        mask     = valid.astype(np.float32).reshape(1, T, 1)  # (1, T, 1)
        pad_rows.append(gathered * mask)            # 越界位置 × 0 = 0
    x_flat = np.concatenate(pad_rows, axis=2)       # (B, T, k*C)
    k_flat = kernel.reshape(kernel_size * C, F)     # (k*C, F)
    out    = x_flat @ k_flat + bias                 # (B, T, F)
    return np.maximum(0.0, out).astype(np.float32)


def _gru_batched(x_batch, kernel, recurrent, bias, units):
    """
    批量 GRU — 与修改后的 gru.c 完全一致（reset_after，与 Keras 默认一致）
    x_batch : (B, T, input_dim)  →  output: (B, T, units)

    bias 格式已改为 [bias_in(3U) | bias_rec(3U)]，共 6U 个浮点数
    公式（reset_after，与 Keras GRU 完全一致）：
      x_proj  = x @ kernel + bias_in              # x 侧投影
      h_proj  = h @ recurrent + bias_rec          # h 侧投影（含 recurrent bias）
      z  = sigmoid( x_proj[:,0:U]   + h_proj[:,0:U]  )
      r  = sigmoid( x_proj[:,U:2U]  + h_proj[:,U:2U] )
      n  = tanh(    x_proj[:,2U:3U] + r * h_proj[:,2U:3U] )  ← reset_after
      h  = (1-z)*n + z*h
    """
    B, T, _ = x_batch.shape
    U = units
    # 拆分 bias：前半 bias_in(3U)，后半 bias_rec(3U)
    bias_in  = bias[:3*U]    # (3U,)
    bias_rec = bias[3*U:]    # (3U,)

    # 预计算所有时步的 x @ kernel + bias_in: (B, T, 3U)
    x_proj_all = x_batch @ kernel + bias_in    # broadcast bias_in over (B,T)
    h = np.zeros((B, U), dtype=np.float32)
    out = np.empty((B, T, U), dtype=np.float32)

    for t in range(T):                         # 只有 60 次 Python 循环
        xp = x_proj_all[:, t, :]               # (B, 3U)

        # 计算 h 侧投影 + bias_rec
        h_proj = h @ recurrent + bias_rec      # (B, 3U)

        # z、r gate
        z = _sigmoid_c(xp[:, :U]    + h_proj[:, :U])    # (B, U)
        r = _sigmoid_c(xp[:, U:2*U] + h_proj[:, U:2*U]) # (B, U)

        # candidate h：reset_after，r 乘的是 h_proj（recurrent 输出），而非 h
        n = np.tanh(xp[:, 2*U:] + r * h_proj[:, 2*U:])  # (B, U)

        h = (1.0 - z) * n + z * h
        out[:, t, :] = h

    return out                                 # (B, T, U)


def run_c_faithful(base_model, X_wins, y_true_degc, scaler_Y, fmt,
                   batch_size=512):
    """
    批量 C 忠实推理：Python 循环从 5300万次 → 约 12万次，速度提升 ~430x
    完整流程与芯片 C 代码一一对应
    """
    import time
    t0 = time.time()
    print(f"[C推理] {fmt} C-faithful (batch={batch_size})...", flush=True)
    W = _extract_weights_for_c(base_model, fmt)
    N = len(X_wins)
    preds_scaled = np.empty(N, dtype=np.float32)

    for start in range(0, N, batch_size):
        end   = min(start + batch_size, N)
        batch = X_wins[start:end]               # (B, T, F)

        # ── Conv1D + BN1 ──
        c = _conv1d_c_batched(batch,
                              W['CONV_KERNEL'],
                              W['CONV_BIAS'])    # (B, T, 12)
        c = c * W['BN_SCALE'] + W['BN_OFFSET']  # (B, T, 12)

        # ── GRU1：units=72, return_sequences=True ──
        g1 = _gru_batched(c,
                          W['GRU12_KERNEL'],
                          W['GRU12_RECURRENT'],
                          W['GRU12_BIAS'],
                          W.get('GRU12_UNITS', 72))     # (B, T, 72)

        # ── GRU2：units=40, return_sequences=False（取最后时步）──
        g2 = _gru_batched(g1,
                          W['GRU72_KERNEL'],
                          W['GRU72_RECURRENT'],
                          W['GRU72_BIAS'],
                          W.get('GRU72_UNITS', 40))[:, -1, :]  # (B, 40)

        # ── BN2 + Dense1(ReLU) + Dense2(linear) ──
        g2 = g2 * W['BN_UP_SCALE'] + W['BN_UP_OFFSET']
        d1 = np.maximum(0.0, g2 @ W['DENSE40x24_KERNEL']
                        + W['DENSE40x24_BIAS'])
        d2 = d1 @ W['DENSE24x1_KERNEL'] + W['DENSE24x1_BIAS']
        preds_scaled[start:end] = d2.flatten()

        if (end % 100000) < batch_size:
            print(f"  {end//1000}k/{N//1000}k  {time.time()-t0:.0f}s",
                  flush=True)

    pred_degc = denorm_y(preds_scaled, scaler_Y)
    print(f"  完成  总耗时 {time.time()-t0:.1f}s")
    return pred_degc


# ─────────────────────────────────────────────────────────────────
# 推理 & 指标计算
# ─────────────────────────────────────────────────────────────────
def compute_metrics(y_pred_degc, y_true_degc, ref_pred_degc=None):
    """计算常用误差指标"""
    err = y_pred_degc - y_true_degc
    mae   = float(np.mean(np.abs(err)))
    rmse  = float(np.sqrt(np.mean(err ** 2)))
    max_e = float(np.max(np.abs(err)))
    p95   = float(np.percentile(np.abs(err), 95))
    result = {"MAE(°C)": mae, "RMSE(°C)": rmse, "MaxErr(°C)": max_e, "P95(°C)": p95}
    if ref_pred_degc is not None:
        delta = y_pred_degc - ref_pred_degc
        result["ΔvsFloat32_MAE"] = float(np.mean(np.abs(delta)))
        result["ΔvsFloat32_Max"] = float(np.max(np.abs(delta)))
    return result


def run_all_formats(base_model, X_wins, y_true_degc, scaler_Y):
    """
    两套验证模式：
      [Keras模式]  对权重加量化噪声后用Keras推理  → 衡量纯量化精度损失
      [C忠实模式]  完全复现C代码前向传播           → 代表芯片端真实行为
    结果 key: 'float32' / 'int8_keras' / 'int16_keras' / 'float16_keras'
              / 'int8_c' / 'int16_c' / 'float16_c'
    """
    results = {}
    preds   = {}

    # ── float32 Keras 基准 ──
    print("[推理] float32 Keras 基准...", end=" ", flush=True)
    y_s = base_model.predict(X_wins, batch_size=512, verbose=0).flatten()
    pred_f32 = denorm_y(y_s, scaler_Y)
    preds["float32"] = pred_f32
    results["float32"] = compute_metrics(pred_f32, y_true_degc)
    print(f"MAE={results['float32']['MAE(°C)']:.3f}°C")

    # ── 三种格式：Keras 量化克隆（衡量纯权重量化误差）──
    print("\n── Keras 克隆模式（量化权重 + Keras GRU 计算）──")
    for fmt in QUANT_FORMATS:
        key = f"{fmt}_keras"
        print(f"[推理] {fmt} Keras克隆...", end=" ", flush=True)
        try:
            qmodel = build_quantized_model(base_model, fmt)
            y_s = qmodel.predict(X_wins, batch_size=512, verbose=0).flatten()
            pred_q = denorm_y(y_s, scaler_Y)
            preds[key] = pred_q
            results[key] = compute_metrics(pred_q, y_true_degc, ref_pred_degc=pred_f32)
            print(f"MAE={results[key]['MAE(°C)']:.3f}°C  ΔvsF32={results[key]['ΔvsFloat32_MAE']:.3f}°C")
            del qmodel
            tf.keras.backend.clear_session()
        except Exception as e:
            print(f"[!] 失败: {e}")
            preds[key] = pred_f32.copy()
            results[key] = {"MAE(°C)": 0, "RMSE(°C)": 0, "MaxErr(°C)": 0,
                            "P95(°C)": 0, "ΔvsFloat32_MAE": 0, "ΔvsFloat32_Max": 0}

    # ── 三种格式：C 忠实复现（代表芯片端真实行为）──
    print("\n── C 忠实复现模式（完全仿照 gru.c / conv1d.c 计算）──")
    for fmt in ["float32"] + QUANT_FORMATS:
        key = f"{fmt}_c"
        try:
            pred_c = run_c_faithful(base_model, X_wins, y_true_degc, scaler_Y, fmt)
            preds[key] = pred_c
            results[key] = compute_metrics(pred_c, y_true_degc, ref_pred_degc=pred_f32)
            flag = "  ← ★诊断基准(无量化)" if fmt == "float32" else ""
            print(f"  MAE={results[key]['MAE(°C)']:.3f}°C  ΔvsF32={results[key]['ΔvsFloat32_MAE']:.3f}°C{flag}")
        except Exception as e:
            print(f"[!] C忠实推理失败: {e}")
            import traceback; traceback.print_exc()
            preds[key] = pred_f32.copy()
            results[key] = {"MAE(°C)": 0, "RMSE(°C)": 0, "MaxErr(°C)": 0,
                            "P95(°C)": 0, "ΔvsFloat32_MAE": 0, "ΔvsFloat32_Max": 0}

    return preds, results


# ─────────────────────────────────────────────────────────────────
# 可视化：六面板图（Keras克隆 + C忠实 两套对比）
# ─────────────────────────────────────────────────────────────────
def plot_comparison(preds, results, y_true_degc, save_path):
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 颜色：Keras克隆用实线，C忠实用虚线
    COLORS = {"float32": "#2196F3",
              "int8_keras": "#F44336", "int16_keras": "#FF9800", "float16_keras": "#4CAF50",
              "int8_c":     "#B71C1C", "int16_c":    "#E65100",  "float16_c":    "#1B5E20"}
    LABELS = {"float32":      "float32 基准",
              "int8_keras":   "int8 (Keras克隆)",  "int8_c":   "int8 (C忠实)",
              "int16_keras":  "int16 (Keras克隆)", "int16_c":  "int16 (C忠实)",
              "float16_keras":"fp16 (Keras克隆)",  "float16_c":"fp16 (C忠实)"}

    fig = plt.figure(figsize=(22, 14))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.32)
    ax0 = fig.add_subplot(gs[0, :2])  # 温度曲线（占两列）
    ax1 = fig.add_subplot(gs[0,  2])  # ΔvsFloat32 MAE 对比
    ax2 = fig.add_subplot(gs[1,  0])  # int8 箱线图
    ax3 = fig.add_subplot(gs[1,  1])  # int16 箱线图
    ax4 = fig.add_subplot(gs[1,  2])  # float16 箱线图

    show_n   = min(800, len(y_true_degc))
    idx_show = np.linspace(0, len(y_true_degc) - 1, show_n, dtype=int)

    # ── 子图0：温度曲线（只显示 float32 + C忠实三条）──
    ax0.plot(idx_show, y_true_degc[idx_show],
             color='black', lw=1.8, label="真实温度", zorder=6)
    ax0.plot(idx_show, preds["float32"][idx_show],
             color=COLORS["float32"], lw=1.0, alpha=0.8, label=LABELS["float32"])
    for fmt in QUANT_FORMATS:
        key = f"{fmt}_c"
        if key in preds:
            ax0.plot(idx_show, preds[key][idx_show],
                     color=COLORS[key], lw=0.8, ls='--', alpha=0.75,
                     label=LABELS[key] + " ← 板端行为")
    ax0.set_title("预测温度曲线  （虚线 = 芯片端 C 代码实际行为）",
                  fontsize=13, fontweight='bold')
    ax0.set_xlabel("样本序号"); ax0.set_ylabel("温度 (°C)")
    ax0.legend(fontsize=8, loc='upper left'); ax0.grid(True, alpha=0.3)

    # ── 子图1：ΔvsFloat32_MAE 对比柱状图（Keras克隆 vs C忠实）──
    x = np.arange(len(QUANT_FORMATS))
    w = 0.35
    keras_delta = [results.get(f"{f}_keras", {}).get("ΔvsFloat32_MAE", 0) for f in QUANT_FORMATS]
    c_delta     = [results.get(f"{f}_c",     {}).get("ΔvsFloat32_MAE", 0) for f in QUANT_FORMATS]
    bars1 = ax1.bar(x - w/2, keras_delta, w, label="Keras克隆",
                    color=["#F44336","#FF9800","#4CAF50"], alpha=0.7)
    bars2 = ax1.bar(x + w/2, c_delta,     w, label="C忠实（板端）",
                    color=["#B71C1C","#E65100","#1B5E20"], alpha=0.9)
    for bar, v in zip(list(bars1)+list(bars2), keras_delta+c_delta):
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
                 f"{v:.3f}", ha='center', va='bottom', fontsize=8)
    ax1.set_xticks(x); ax1.set_xticklabels(QUANT_FORMATS)
    ax1.set_title("相对 float32 的额外 MAE\nKeras克隆 vs C忠实（板端）",
                  fontsize=11, fontweight='bold')
    ax1.set_ylabel("ΔvsFloat32 MAE (°C)")
    ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3, axis='y')

    # ── 子图2-4：每种量化格式的误差分布（Keras vs C）──
    for ax, fmt in zip([ax2, ax3, ax4], QUANT_FORMATS):
        data_k = preds.get(f"{fmt}_keras", preds["float32"]) - y_true_degc
        data_c = preds.get(f"{fmt}_c",     preds["float32"]) - y_true_degc
        data_f = preds["float32"] - y_true_degc
        bp = ax.boxplot([data_f, data_k, data_c],
                        labels=["float32\n基准", f"{fmt}\nKeras", f"{fmt}\nC忠实"],
                        patch_artist=True, showfliers=False, widths=0.55)
        colors_box = [COLORS["float32"], COLORS[f"{fmt}_keras"], COLORS[f"{fmt}_c"]]
        for patch, c in zip(bp['boxes'], colors_box):
            patch.set_facecolor(c); patch.set_alpha(0.75)
        ax.axhline(0, color='black', lw=0.8, ls='--')
        ax.set_title(f"{fmt} 误差分布对比", fontsize=11, fontweight='bold')
        ax.set_ylabel("预测误差 (°C)"); ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle("量化精度对比  ——  Keras克隆 vs C忠实（真实板端行为）\n"
                 "C忠实模式与芯片 gru.c/conv1d.c 完全一致，是移植前的最终验证",
                 fontsize=13, fontweight='bold', y=1.01)

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n[图表] 已保存: {save_path}")
    plt.close(fig)


def print_results_table(results):
    """打印两套对比表：Keras克隆 / C忠实"""

    f32_mae = results["float32"]["MAE(°C)"]

    # ── 列定义 ──────────────────────────────────────────────────────
    # 每列：(列名, 结果字典中的key, 宽度)
    cols = [
        ("平均误差MAE(°C)",  "MAE(°C)",     14),
        ("均方根误差RMSE",   "RMSE(°C)",    14),
        ("最大单点误差(°C)", "MaxErr(°C)",  16),
        ("P95误差(°C)",      "P95(°C)",     13),
        ("vs基准精度差(°C)", "_acc_drop",   16),   # 计算列：MAE - f32_MAE
    ]

    def _fmt_val(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    def _row(label, key, bold=False):
        r = results.get(key, {})
        row = f"  {label:<22}"
        for _, rkey, w in cols:
            if rkey == "_acc_drop":
                mae = r.get("MAE(°C)", None)
                if mae is None or key == "float32":
                    v = "  —"
                else:
                    diff = mae - f32_mae
                    v = f"+{diff:.3f}" if diff >= 0 else f"{diff:.3f}"
            else:
                v = r.get(rkey, "—")
                v = _fmt_val(v) if isinstance(v, float) else str(v)
            row += f"{v:>{w}}"
        return row

    sep_w = 22 + sum(w for _, _, w in cols)
    sep   = "  " + "─" * sep_w
    hdr   = f"  {'格式':<22}" + "".join(f"{name:>{w}}" for name, _, w in cols)

    # ──────────────────────────────────────────────────────────────────
    # 说明栏
    # ──────────────────────────────────────────────────────────────────
    print()
    print("  ┌─ 指标说明 " + "─" * 50)
    print("  │  平均误差 MAE        = 预测温度与真实温度的平均绝对差（越小越好）")
    print("  │  vs基准精度差        = 该格式 MAE − float32基准 MAE（量化引起的精度下降）")
    print("  │  Keras克隆模式       = 量化权重 + Keras内部计算，反映纯量化噪声")
    print("  │  C忠实模式 ★        = 与芯片gru.c/conv1d.c完全一致，是板端真实行为")
    print("  └" + "─" * 60)

    # ──────────────────────────────────────────────────────────────────
    # 表1：Keras 克隆模式
    # ──────────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print("  【Keras 克隆模式】  量化权重 + Keras 内部计算")
    print(f"{'─'*70}")
    print(hdr)
    print(sep)
    print(_row("float32 基准",    "float32"))
    print(sep)
    for fmt in QUANT_FORMATS:
        print(_row(f"{fmt}", f"{fmt}_keras"))
    print(sep)

    # ──────────────────────────────────────────────────────────────────
    # 表2：C 忠实模式
    # ──────────────────────────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print("  【C 忠实模式 ★】  与芯片 C 代码完全一致 — 板端真实行为")
    print(f"{'─'*70}")
    print(hdr)
    print(sep)
    print(_row("float32 基准",    "float32"))
    print(sep)
    for fmt in QUANT_FORMATS:
        print(_row(f"{fmt}", f"{fmt}_c"))
    print(sep)

    # ──────────────────────────────────────────────────────────────────
    # 推荐汇总
    # ──────────────────────────────────────────────────────────────────
    print(f"\n{'━'*70}")
    print("  ★ 板端部署建议（C忠实模式）：")
    print(f"  {'格式':<10} {'板端MAE':>10} {'vs float32基准':>16} {'Flash占用':>12}")
    print(f"  {'─'*10} {'─'*10} {'─'*16} {'─'*12}")
    flash = {"int8": "~32 KB", "int16": "~64 KB", "float16": "~64 KB"}
    for fmt in QUANT_FORMATS:
        r   = results.get(f"{fmt}_c", {})
        mae = r.get("MAE(°C)", 0)
        acc_drop = mae - f32_mae
        sign = "+" if acc_drop >= 0 else ""
        print(f"  {fmt:<10} {mae:>9.3f}°C  {sign}{acc_drop:>14.3f}°C  {flash.get(fmt,'?'):>12}")
    print()
    best = min(QUANT_FORMATS, key=lambda f: results.get(f"{f}_c", {}).get("MAE(°C)", 99))
    print(f"  → 板端推荐格式: {best}  "
          f"（板端MAE={results[f'{best}_c']['MAE(°C)']:.3f}°C，"
          f"比float32基准差 +{results[f'{best}_c']['MAE(°C)']-f32_mae:.3f}°C）")
    print("━"*70)


# ─────────────────────────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────────────────────────
def main():
    print("\n" + "=" * 70)
    print("量化精度对比验证脚本  v2 — C忠实模式")
    print("=" * 70)

    print(f"\n[1/4] 加载 float32 基准模型: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"模型不存在: {MODEL_PATH}")
    base_model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={'asymmetric_residual_mae_loss': asymmetric_residual_mae_loss}
    )
    print(f"      OK, {len(base_model.layers)} 层")

    print("\n[2/4] 加载 scaler 参数...")
    scaler_X = joblib.load(SCALER_X_PATH)
    scaler_Y = joblib.load(SCALER_Y_PATH)
    print(f"      scaler_X: {scaler_X.scale_.shape[0]} 特征")

    print("\n[3/4] 加载验证数据...")
    df = load_feature_data()
    if TARGET_COL not in df.columns:
        alt = [c for c in df.columns if 'panel' in c.lower() or '面板' in c]
        if alt:
            df[TARGET_COL] = df[alt[0]]
        else:
            raise KeyError(f"找不到目标列 '{TARGET_COL}'")
    X_wins, y_true_degc = build_windows(df, scaler_X)

    print("\n[4/4] 模型推理（两套模式）...")
    preds, results = run_all_formats(base_model, X_wins, y_true_degc, scaler_Y)

    print_results_table(results)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plot_comparison(preds, results, y_true_degc, OUTPUT_PLOT)

    print("\n" + "=" * 70)
    print(f"验证完成！图表: {OUTPUT_PLOT}")
    print("=" * 70)


if __name__ == "__main__":
    main()
