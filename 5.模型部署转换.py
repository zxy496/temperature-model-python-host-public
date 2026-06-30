# -*- coding: utf-8 -*-
"""
模型部署转换脚本 v2（纯C推理导出）
功能：
1. 加载 Keras 模型，逐层提取权重
2. 对权重矩阵做对称 int8 量化（偏置/BN 保持 float32）
3. 折叠 BatchNormalization 到仿射变换
4. 预合并 GRU bias（input + recurrent）
5. 输出 model_weights.h（C 数组）和 scaler_params.h
"""

import os
import numpy as np
import tensorflow as tf
import joblib
from collections import OrderedDict

# ==================== 配置区 ====================
MODEL_PATH    = r"F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\模型实验0528-3\best_lstm_model_holdout.keras"
SCALER_X_PATH = r"F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\模型实验0528-3\scaler_X.pkl"
SCALER_Y_PATH = r"F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\模型实验0528-3\scaler_Y.pkl"
OUTPUT_DIR    = r"F:\温度模型\面板温度实验数据汇总\5月数据汇总\特征0528\模型实验0528-3\deploy_c"

LOOK_BACK  = 60
N_FEATURES = 11
# 特征方案 v0528（11维）与 特征实验0528.py / 上位机保持完全一致
FEATURE_ORDER = [
    "ring_mean", "ADmax", "ADmax_ADmin", "Center_Ring",   # A组(4) 原始ADC
    "Power_x_Current", "PxI_EMA120",                      # D组(2) P×I（替代原Power/PW_EMA120）
    "ADrise_max_30", "ADrise_range_30",                    # E组(2) 原始ADC差分
    "ADmin_Rise", "Center_minus_ADmin",                    # F组(2) 原始ADC
    "ADmax_AD2nd",                                         # G组(1) 热场集中度（0528新增）
]
# ===============================================

def quantize_symmetric_int8(arr):
    """对称逐张量 int8 量化：scale = max(abs) / 127.0"""
    arr_f = arr.astype(np.float32)
    abs_max = np.max(np.abs(arr_f))
    if abs_max < 1e-12:
        return np.zeros(arr_f.shape, dtype=np.int8), 0.0
    scale = abs_max / 127.0
    q = np.clip(np.round(arr_f / scale), -128, 127).astype(np.int8)
    return q, float(scale)


def quantize_symmetric_int16(arr):
    """对称逐张量 int16 量化：scale = max(abs) / 32767.0"""
    arr_f = arr.astype(np.float32)
    abs_max = np.max(np.abs(arr_f))
    if abs_max < 1e-12:
        return np.zeros(arr_f.shape, dtype=np.int16), 0.0
    scale = abs_max / 32767.0
    q = np.clip(np.round(arr_f / scale), -32768, 32767).astype(np.int16)
    return q, float(scale)


def fold_batchnorm(gamma, beta, moving_mean, moving_var, eps=1e-3):
    """折叠 BN 为 y = x * fold_scale + fold_offset"""
    inv_std = 1.0 / np.sqrt(moving_var + eps)
    fold_scale = (gamma * inv_std).astype(np.float32)
    fold_offset = (beta - moving_mean * fold_scale).astype(np.float32)
    return fold_scale, fold_offset


def arr_to_c_int8(arr, name, indent=0):
    """将 int8 数组格式化为 C 字符串"""
    pad = "    " * max(indent, 0)
    flat = arr.flatten()
    lines = []
    for i in range(0, len(flat), 16):
        chunk = flat[i:i+16]
        lines.append(pad + "    " + ", ".join(str(int(x)) for x in chunk))
    body = ",\n".join(lines)
    return f"static const int8_t  {name}[{len(flat)}] = {{\n{body}\n}};\n"


def arr_to_c_int16(arr, name, indent=0):
    """将 int16 数组格式化为 C 字符串"""
    pad = "    " * max(indent, 0)
    flat = arr.flatten()
    lines = []
    for i in range(0, len(flat), 16):
        chunk = flat[i:i+16]
        lines.append(pad + "    " + ", ".join(str(int(x)) for x in chunk))
    body = ",\n".join(lines)
    return f"static const int16_t {name}[{len(flat)}] = {{\n{body}\n}};\n"


def arr_to_c_fp16_uint16(arr, name, indent=0):
    """将 float32 数组转 float16 后以 uint16 hex 格式输出 C 数组
    C端用 fp16_to_f32() 解码，无需 scale，精度约0.1%"""
    pad = "    " * max(indent, 0)
    arr_f16 = arr.astype(np.float16)
    raw_u16 = arr_f16.view(np.uint16).flatten()
    lines = []
    for i in range(0, len(raw_u16), 16):
        chunk = raw_u16[i:i+16]
        lines.append(pad + "    " + ", ".join(f"0x{x:04X}U" for x in chunk))
    body = ",\n".join(lines)
    return f"static const uint16_t {name}[{len(raw_u16)}] = {{\n{body}\n}};\n"


def arr_to_c_float(arr, name, indent=0):
    """将 float32 数组格式化为 C 字符串"""
    pad = "    " * max(indent, 0)
    flat = arr.flatten()
    lines = []
    for i in range(0, len(flat), 8):
        chunk = flat[i:i+8]
        lines.append(pad + "    " + ", ".join(f"{x:.8f}f" for x in chunk))
    body = ",\n".join(lines)
    return f"static const float   {name}[{len(flat)}] = {{\n{body}\n}};\n"


def scalar_to_c_float(val, name):
    return f"static const float   {name} = {val:.8f}f;\n"


def emit_kernel(W, arr, name, fmt, stats_lines, info_tag):
    """统一的权重矩阵量化导出辅助函数
    W:           输出回调(字符串 -> 写入文件)
    fmt:         'int8' | 'int16' | 'float16'
    stats_lines: 收集量化误差统计注释
    """
    arr_f = arr.astype(np.float32)
    if fmt == "int8":
        q, s = quantize_symmetric_int8(arr_f)
        W(arr_to_c_int8(q, name))
        W(scalar_to_c_float(s, f"{name}_SCALE"))
        dq = q.astype(np.float32) * s
        max_err = float(np.max(np.abs(arr_f - dq)))
        stats_lines.append(
            f"//   {info_tag}: int8   scale={s:.8f}  max_quant_err={max_err:.6f}"
        )
    elif fmt == "int16":
        q, s = quantize_symmetric_int16(arr_f)
        W(arr_to_c_int16(q, name))
        W(scalar_to_c_float(s, f"{name}_SCALE"))
        dq = q.astype(np.float32) * s
        max_err = float(np.max(np.abs(arr_f - dq)))
        stats_lines.append(
            f"//   {info_tag}: int16  scale={s:.10f}  max_quant_err={max_err:.8f}"
        )
    elif fmt == "float16":
        W(arr_to_c_fp16_uint16(arr_f, name))
        dq = arr_f.astype(np.float16).astype(np.float32)
        max_err = float(np.max(np.abs(arr_f - dq)))
        stats_lines.append(
            f"//   {info_tag}: fp16   (no scale)   max_quant_err={max_err:.8f}"
        )


def extract_layer_weights(model):
    """按拓扑顺序遍历所有有权重的层"""
    layers_info = []
    for layer in model.layers:
        w_list = layer.get_weights()
        if not w_list:
            continue
        layer_class = layer.__class__.__name__
        layer_cfg = layer.get_config()
        layer_name = layer.name
        layers_info.append({
            'name': layer_name,
            'class': layer_class,
            'config': layer_cfg,
            'weights': w_list
        })
    return layers_info


def export_model_weights(layers_info, output_dir, fmt="int8"):
    """生成 model_weights.h（支持 fmt='int8' / 'int16' / 'float16'）"""
    path = os.path.join(output_dir, "model_weights.h")
    lines = []
    W = lambda s: lines.append(s)
    W("// model_weights.h  (auto-generated by 5.模型部署转换.py, DO NOT EDIT)")
    W("// Model: Conv1D(12,k=3) -> BN -> GRU(72) -> GRU(40) -> BN -> Dense(24) -> Dense(1)")
    W(f"// look_back={LOOK_BACK}, n_features={N_FEATURES}")
    W(f"// Quantization format : {fmt}  (weight kernels only; biases & BN kept float32)")
    W("")
    W("#ifndef MODEL_WEIGHTS_H")
    W("#define MODEL_WEIGHTS_H")
    W("")
    W("#include <stdint.h>")
    W("")

    # 统计信息
    total_quant_params = 0
    stats_lines = []
    bn_count = 0   # BN 层计数器，用于生成 BN1_/BN2_ 前缀

    # ── 遍历层 ─────────────────────────────
    for info in layers_info:
        name = info['name']
        cls = info['class']
        w = info['weights']
        cfg = info['config']

        if cls == 'Conv1D':
            kernel, bias = w[0], w[1]
            k_h, k_cin, k_filters = kernel.shape
            W(f"// ── {name} ── Conv1D  kernel_size={k_h}  in={k_cin}  filters={k_filters} ──")
            emit_kernel(W, kernel, "CONV_KERNEL", fmt, stats_lines,
                        f"{name} kernel({k_h},{k_cin},{k_filters}) {kernel.size}p")
            total_quant_params += kernel.size
            W(arr_to_c_float(bias.astype(np.float32), "CONV_BIAS"))
            W("")

        elif cls == 'BatchNormalization':
            gamma, beta, mean, var = w[0], w[1], w[2], w[3]
            eps_ = cfg.get('epsilon', 1e-3)
            fs, fo = fold_batchnorm(gamma, beta, mean, var, eps_)
            bn_count += 1
            bn_prefix = f"BN{bn_count}"   # → BN1_ / BN2_ / ...
            W(f"// ── {name} ── BatchNorm (folded)  size={len(fs)} ──")
            W(arr_to_c_float(fs, f"{bn_prefix}_SCALE"))
            W(arr_to_c_float(fo, f"{bn_prefix}_OFFSET"))
            W("")

        elif cls in ('GRU', 'LSTM'):
            units = cfg['units']
            input_dim = w[0].shape[0] if len(w) >= 3 else 0
            rnn_type = cls

            if rnn_type == 'GRU':
                kernel = w[0]           # (input_dim, 3*units)
                recurrent = w[1]        # (units, 3*units)
                bias_total = w[2].astype(np.float32) if len(w) >= 3 else None

                # reset_after requires bias_in and bias_rec to stay separate
                # bias layout exported: [bias_in(3U) | bias_rec(3U)], total 6*units floats
                # gru.c will split them at runtime: bias_in=bias[0:3U], bias_rec=bias[3U:6U]
                if bias_total is not None and bias_total.ndim == 2 and bias_total.shape[0] == 2:
                    bias_in  = bias_total[0].astype(np.float32)   # (3*units,)
                    bias_rec = bias_total[1].astype(np.float32)   # (3*units,)
                    split_bias = np.concatenate([bias_in, bias_rec])  # (6*units,)
                    bias_tag = "split [bias_in(3U)|bias_rec(3U)] for reset_after"
                else:
                    # fallback: single bias → treat as input bias, zero recurrent bias
                    b = bias_total[0] if bias_total.ndim == 2 else bias_total
                    split_bias = np.concatenate([b.astype(np.float32),
                                                 np.zeros_like(b)])
                    bias_tag = "single bias padded (fallback)"

                ret_seq = cfg.get('return_sequences', False)
                W(f"// ── {name} ── GRU  units={units}  input_dim={input_dim}  return_seq={ret_seq} ──")
                W(f"// Gate order: [0:{units}]=z(update)  [{units}:{2*units}]=r(reset)  [{2*units}:{3*units}]=h(new)")
                W(f"// bias layout: [bias_in(3U)|bias_rec(3U)], total {len(split_bias)} floats")

                emit_kernel(W, kernel, f"GRU{input_dim}_KERNEL", fmt, stats_lines,
                            f"{name} kernel({input_dim},{3*units}) {kernel.size}p")
                emit_kernel(W, recurrent, f"GRU{input_dim}_RECURRENT", fmt, stats_lines,
                            f"{name} recurrent({units},{3*units}) {recurrent.size}p")
                total_quant_params += kernel.size + recurrent.size

                W(arr_to_c_float(split_bias, f"GRU{input_dim}_BIAS"))
                W("")
                stats_lines.append(f"//   {name} bias: {bias_tag}")

            elif rnn_type == 'LSTM':
                W(f"// ── {name} ── LSTM  (skipped, not used in this model) ──")
                W("")

        elif cls == 'Dense':
            kernel, bias = w[0], w[1]
            din, dout = kernel.shape
            W(f"// ── {name} ── Dense  in={din}  out={dout} ──")
            emit_kernel(W, kernel, f"DENSE{din}x{dout}_KERNEL", fmt, stats_lines,
                        f"{name} kernel({din},{dout}) {kernel.size}p")
            total_quant_params += kernel.size
            W(arr_to_c_float(bias.astype(np.float32), f"DENSE{din}x{dout}_BIAS"))
            W("")

        else:
            W(f"// ── {name} ── {cls} (skipped, no quantized weight export) ──")
            W("")

    # ── 摘要 ──
    W("// ────────────────────────────────────────────────────────")
    W(f"// QUANT SUMMARY [{fmt}]: total quantized weight params = {total_quant_params}")
    W("// (biases and BN params kept as float32)")
    for s in stats_lines:
        W(s)
    W("")
    W("#endif  // MODEL_WEIGHTS_H")

    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write("\n".join(lines) + "\n")

    dtype_bytes = {"int8": 1, "int16": 2, "float16": 2}
    nbytes = total_quant_params * dtype_bytes.get(fmt, 1)
    print(f"[OK] [{fmt}] 已写入: {path}")
    print(f"     量化权重量 = {total_quant_params} params ≈ {nbytes / 1024:.1f} KB")
    return total_quant_params


def export_scaler_params(scaler_X, scaler_Y, output_dir):
    """生成 scaler_params.h"""
    path = os.path.join(output_dir, "scaler_params.h")
    lines = []
    W = lambda s: lines.append(s)
    W("// scaler_params.h  (auto-generated, DO NOT EDIT)")
    W("// MinMaxScaler: X_scaled[i] = x_raw[i] * X_SCALE[i] + X_MIN[i]")
    W("// Denorm Y:     y_real = (y_scaled - Y_MIN) / Y_SCALE")
    W(f"// Feature order ({N_FEATURES}):")
    for i, fname in enumerate(FEATURE_ORDER):
        W(f"//   [{i}] {fname}")
    W("")
    W("#ifndef SCALER_PARAMS_H")
    W("#define SCALER_PARAMS_H")
    W("")

    x_scale = scaler_X.scale_.astype(np.float32)
    x_min = scaler_X.min_.astype(np.float32)

    W(arr_to_c_float(x_scale, f"SCALER_X_SCALE"))
    W(arr_to_c_float(x_min, f"SCALER_X_MIN"))

    W("")
    W("// ── Output scaler ────────────────────────────────────────")
    W(scalar_to_c_float(float(scaler_Y.scale_[0]), "SCALER_Y_SCALE"))
    W(scalar_to_c_float(float(scaler_Y.min_[0]), "SCALER_Y_MIN"))
    W("")
    W("#endif  // SCALER_PARAMS_H")

    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write("\n".join(lines) + "\n")
    print(f"[OK] 已写入: {path}")
    print(f"     X scale range: [{x_scale.min():.6f}, {x_scale.max():.6f}]")
    print(f"     X min range:   [{x_min.min():.4f}, {x_min.max():.4f}]")
    print(f"     Y scale = {scaler_Y.scale_[0]:.6f}, Y min = {scaler_Y.min_[0]:.4f}")


def print_layer_summary(layers_info):
    """打印每层的关键信息"""
    print("\n" + "=" * 70)
    print("模型层结构总览:")
    print("-" * 70)
    for i, info in enumerate(layers_info):
        name = info['name']
        cls = info['class']
        w_shapes = [w.shape for w in info['weights']]
        params = sum(int(np.prod(s)) for s in w_shapes)
        print(f"  [{i:2d}] {name:30s}  {cls:20s}  shapes={str(w_shapes):40s}  params={params}")
    print("=" * 70)


def main():
    # ── 三种量化格式 ──
    QUANT_FORMATS = ["int8", "int16", "float16"]

    print("\n" + "=" * 70)
    print("模型部署转换 v3 — 三格式量化权重批量导出")
    print(f"量化格式: {QUANT_FORMATS}")
    print("=" * 70)

    # ── 1. 加载模型 ──
    print(f"\n[1/4] 加载模型: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"      OK, {len(model.layers)} 层")

    # ── 2. 提取层信息 ──
    print("\n[2/4] 提取层权重...")
    layers_info = extract_layer_weights(model)
    print_layer_summary(layers_info)

    # ── 3. 批量导出三种量化格式 ──
    print("\n[3/4] 批量导出三种量化格式...")
    summary = {}
    for fmt in QUANT_FORMATS:
        sub_dir = os.path.join(OUTPUT_DIR, fmt)
        os.makedirs(sub_dir, exist_ok=True)
        n = export_model_weights(layers_info, sub_dir, fmt=fmt)
        summary[fmt] = n

    # ── 4. 加载并导出 scaler（三份目录各一份，内容相同）──
    print("\n[4/4] 加载 scaler 参数并导出...")
    if not os.path.exists(SCALER_X_PATH):
        raise FileNotFoundError(f"找不到 scaler_X: {SCALER_X_PATH}")
    if not os.path.exists(SCALER_Y_PATH):
        raise FileNotFoundError(f"找不到 scaler_Y: {SCALER_Y_PATH}")

    scaler_X = joblib.load(SCALER_X_PATH)
    scaler_Y = joblib.load(SCALER_Y_PATH)
    print(f"      scaler_X: {scaler_X.scale_.shape[0]} 特征")

    for fmt in QUANT_FORMATS:
        sub_dir = os.path.join(OUTPUT_DIR, fmt)
        export_scaler_params(scaler_X, scaler_Y, sub_dir)

    # ── 最终报告 ──
    print("\n" + "=" * 70)
    print("全部导出完成!")
    print(f"根输出目录: {OUTPUT_DIR}")
    dtype_bytes = {"int8": 1, "int16": 2, "float16": 2}
    for fmt, n in summary.items():
        kb = n * dtype_bytes[fmt] / 1024
        print(f"  [{fmt:8s}]  {OUTPUT_DIR}/{fmt}/  → {n} params ≈ {kb:.1f} KB")
    print("=" * 70)
    print("\n下一步: 运行 7.量化精度对比验证.py 查看三种格式的精度损失")


if __name__ == "__main__":
    main()