# -*- coding: utf-8 -*-
"""
ONNX格式转换脚本 - 用于Windows PC端部署
功能：
1. 将 Keras 模型转换为 ONNX 格式 (.onnx)
2. 导出归一化参数为 C++ 可用格式
3. 验证 ONNX 模型的正确性
4. 生成 C++ 头文件
"""

import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import onnx
import tf2onnx
from sklearn.preprocessing import MinMaxScaler
import tensorflow.keras.backend as K

# =================配置区=================
# 🔧 使用说明：
# 1. 如果在本地Windows运行，请修改下面的路径为您的实际路径
# 2. 如果在Linux/云端运行，脚本会自动检测并使用当前目录
# 3. 可以通过命令行参数指定路径：python script.py <模型目录路径>

# # 方式1：自动检测路径（推荐）
# SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)  # 项目根目录



PROJECT_ROOT = r"F:\model"



# 如果命令行提供了路径，优先使用命令行参数
if len(sys.argv) > 1:
    PROJECT_ROOT = sys.argv[1]
    print(f"使用命令行指定的路径: {PROJECT_ROOT}")

# 1. 路径配置（基于PROJECT_ROOT自动构建）
# 🔧 重要：MODEL_DIR 现在直接使用 PROJECT_ROOT，因为模型文件就在这个目录下
MODEL_DIR = PROJECT_ROOT  # 模型文件直接在项目根目录

DATA_FILE = r'F:\model\lstm_training_data_residual.csv'
MODEL_PATH = os.path.join(MODEL_DIR, 'best_lstm_model_holdout.keras')
SCALER_X_PATH = os.path.join(MODEL_DIR, 'scaler_X.pkl')
SCALER_Y_PATH = os.path.join(MODEL_DIR, 'scaler_Y.pkl')
OUTPUT_DIR = os.path.join(MODEL_DIR, 'deploy_onnx')  # ONNX输出目录

# 2. LSTM 窗口长度
LOOK_BACK = 60
# ========================================

print("="*70)
print("ONNX格式转换脚本 - PC端部署")
print("="*70)
print(f"\n📂 当前配置:")
print(f"   项目根目录: {PROJECT_ROOT}")
print(f"   模型目录:   {MODEL_DIR}")
print(f"   输出目录:   {OUTPUT_DIR}")
print(f"   数据文件:   {DATA_FILE}")
print(f"   模型文件:   {MODEL_PATH}")
print("="*70)

# 检查路径是否存在
def check_paths():
    """检查必要的文件和目录是否存在"""
    print("\n🔍 检查文件...")
    
    issues = []
    
    # 检查模型文件
    if not os.path.exists(MODEL_PATH):
        issues.append(f"❌ 模型文件不存在: {MODEL_PATH}")
    else:
        print(f"   ✅ 模型文件存在")
    
    # 检查Scaler文件
    if not os.path.exists(SCALER_X_PATH):
        issues.append(f"❌ Scaler_X文件不存在: {SCALER_X_PATH}")
    else:
        print(f"   ✅ Scaler_X文件存在")
        
    if not os.path.exists(SCALER_Y_PATH):
        issues.append(f"❌ Scaler_Y文件不存在: {SCALER_Y_PATH}")
    else:
        print(f"   ✅ Scaler_Y文件存在")
    
    # 检查数据文件（可选）
    if not os.path.exists(DATA_FILE):
        print(f"   ⚠️  训练数据文件不存在（影响特征名称获取，不影响转换）: {DATA_FILE}")
    else:
        print(f"   ✅ 训练数据文件存在")
    
    if issues:
        print(f"\n❌ 发现 {len(issues)} 个问题:")
        for issue in issues:
            print(f"   {issue}")
        print("\n💡 解决方案:")
        print("   1. 检查路径配置是否正确")
        print("   2. 确保已运行训练脚本生成模型文件")
        print("   3. 如果文件在其他位置，请修改脚本中的PROJECT_ROOT路径")
        return False
    
    print("\n✅ 所有必要文件检查通过！")
    return True

def asymmetric_residual_mae_loss(y_true, y_pred):
    """自定义非对称MAE损失函数 - 与训练脚本保持一致，加载模型时需要"""
    error = y_pred - y_true
    under_penalty = 2.8
    weights = tf.where(error < 0.0, under_penalty, 1.0)
    return K.mean(weights * K.abs(error))

def generate_cpp_scaler_header(scaler_x, scaler_y, feature_names=None):
    """生成 C++ 头文件，包含归一化参数"""
    
    header_content = """// =====================================================
// 自动生成的归一化参数头文件
// 由 6.转换为ONNX格式_PC端部署.py 生成
// =====================================================

#ifndef NORMALIZATION_PARAMS_H
#define NORMALIZATION_PARAMS_H

#include <vector>

namespace AIModel {

// 输入特征数量
constexpr int NUM_FEATURES = """ + str(len(scaler_x.scale_)) + """;

// 时间窗口长度
constexpr int LOOK_BACK = """ + str(LOOK_BACK) + """;

// 输入归一化参数 (MinMaxScaler)
// 公式: X_normalized = X * scale + offset
const float INPUT_SCALE[NUM_FEATURES] = {
    """ + ",\\n    ".join([f"{x:.10f}f" for x in scaler_x.scale_]) + """
};

const float INPUT_OFFSET[NUM_FEATURES] = {
    """ + ",\\n    ".join([f"{x:.10f}f" for x in scaler_x.min_]) + """
};
"""

    if feature_names:
        header_content += """
// 特征名称（用于调试）
const char* FEATURE_NAMES[NUM_FEATURES] = {
    """ + ",\\n    ".join([f'"{name}"' for name in feature_names]) + """
};
"""

    # 输出反归一化参数
    y_scale_inv = 1.0 / scaler_y.scale_[0]
    y_offset_inv = -scaler_y.min_[0] / scaler_y.scale_[0]
    
    header_content += """
// 输出反归一化参数
// 公式: Y_real = Y_pred * OUTPUT_SCALE + OUTPUT_OFFSET
constexpr float OUTPUT_SCALE = """ + f"{y_scale_inv:.10f}f" + """;
constexpr float OUTPUT_OFFSET = """ + f"{y_offset_inv:.10f}f" + """;

// 辅助函数：归一化输入数据
inline void NormalizeInput(const std::vector<float>& raw_input, 
                          std::vector<float>& normalized_output) {
    normalized_output.resize(NUM_FEATURES);
    for (int i = 0; i < NUM_FEATURES; i++) {
        normalized_output[i] = raw_input[i] * INPUT_SCALE[i] + INPUT_OFFSET[i];
    }
}

// 辅助函数：反归一化输出数据
inline float DenormalizeOutput(float normalized_value) {
    return normalized_value * OUTPUT_SCALE + OUTPUT_OFFSET;
}

} // namespace AIModel

#endif // NORMALIZATION_PARAMS_H
"""
    
    return header_content

def verify_onnx_model(onnx_path, keras_model, test_data):
    """验证ONNX模型输出与Keras模型一致"""
    import onnxruntime as ort
    
    print("\\n>>> 验证ONNX模型准确性...")
    
    # 加载ONNX模型
    ort_session = ort.InferenceSession(onnx_path)
    
    # 获取输入名称
    input_name = ort_session.get_inputs()[0].name
    
    # Keras预测
    keras_pred = keras_model.predict(test_data, verbose=0)
    
    # ONNX预测
    onnx_pred = ort_session.run(None, {input_name: test_data})[0]
    
    # 计算误差
    max_diff = np.max(np.abs(keras_pred - onnx_pred))
    mean_diff = np.mean(np.abs(keras_pred - onnx_pred))
    
    print(f"   最大误差: {max_diff:.8f}")
    print(f"   平均误差: {mean_diff:.8f}")
    
    if max_diff < 1e-5:
        print("   ✅ 验证通过！ONNX模型与Keras模型输出一致")
        return True
    else:
        print("   ⚠️ 警告：误差较大，请检查转换过程")
        return False

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    print("="*60)
    print("ONNX格式转换 - 用于Windows PC端部署")
    print("="*60)
    
    # 1. 加载Keras模型
    print(f"\\n>>> 加载Keras模型: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print("❌ 错误: 模型文件不存在！")
        return
    
    model = tf.keras.models.load_model(
        MODEL_PATH, 
        custom_objects={'asymmetric_residual_mae_loss': asymmetric_residual_mae_loss}
    )
    
    print("✅ 模型加载成功")
    print(f"   输入形状: {model.input_shape}")
    print(f"   输出形状: {model.output_shape}")
    
    # 2. 转换为ONNX
    print("\\n>>> 转换为ONNX格式...")
    
    # 准备转换
    input_signature = [tf.TensorSpec(model.input_shape, tf.float32, name='input')]
    
    onnx_path = os.path.join(OUTPUT_DIR, 'lstm_model.onnx')
    
    try:
        # 使用tf2onnx转换
        model_proto, _ = tf2onnx.convert.from_keras(
            model,
            input_signature=input_signature,
            opset=13,  # ONNX opset版本
            output_path=onnx_path
        )
        
        print(f"✅ ONNX模型已保存: {onnx_path}")
        
        # 显示模型信息
        file_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
        print(f"   文件大小: {file_size_mb:.2f} MB")
        
    except Exception as e:
        print(f"❌ 转换失败: {e}")
        print("\\n请确保已安装: pip install tf2onnx onnx onnxruntime")
        return
    
    # 3. 加载Scaler并生成C++头文件
    print("\\n>>> 生成C++归一化参数头文件...")
    
    if not os.path.exists(SCALER_X_PATH) or not os.path.exists(SCALER_Y_PATH):
        print("❌ 错误: 找不到Scaler文件！")
        return
    
    scaler_x = joblib.load(SCALER_X_PATH)
    scaler_y = joblib.load(SCALER_Y_PATH)
    
    # 尝试获取特征名称
    feature_names = None
    exclude_cols = ['Target_Panel', 'Target_Delta_S1', 'Sample_ID']
    if os.path.exists(DATA_FILE):
        df = pd.read_csv(DATA_FILE, nrows=1)
        feature_names = [c for c in df.columns if c not in exclude_cols]
    
    # 生成头文件
    header_content = generate_cpp_scaler_header(scaler_x, scaler_y, feature_names)
    header_path = os.path.join(OUTPUT_DIR, 'NormalizationParams.h')
    
    with open(header_path, 'w', encoding='utf-8') as f:
        f.write(header_content)
    
    print(f"✅ C++头文件已保存: {header_path}")
    
    # 4. 验证ONNX模型
    if os.path.exists(DATA_FILE):
        try:
            # 准备测试数据
            df = pd.read_csv(DATA_FILE)
            df = df.replace([np.inf, -np.inf], np.nan).dropna()
            
            exclude_cols = ['Target_Panel', 'Target_Delta_S1', 'Sample_ID']
            feature_cols = [c for c in df.columns if c not in exclude_cols]
            
            X_data = scaler_x.transform(df[feature_cols].values)
            
            # 创建测试样本（取前10个窗口）
            test_samples = []
            for i in range(min(10, len(X_data) - LOOK_BACK)):
                window = X_data[i : i + LOOK_BACK]
                test_samples.append(window)
            
            test_data = np.array(test_samples, dtype=np.float32)
            
            # 验证
            verify_onnx_model(onnx_path, model, test_data)
            
        except Exception as e:
            print(f"⚠️ 验证过程出错: {e}")
    
    # 5. 生成使用说明
    readme_content = f"""# ONNX模型部署指南

## 📦 生成的文件

1. **lstm_model.onnx** - ONNX格式的模型文件
   - 用于ONNX Runtime推理
   - 支持Windows/Linux/MacOS

2. **NormalizationParams.h** - C++归一化参数头文件
   - 包含输入特征的归一化参数
   - 包含输出的反归一化参数
   - 可直接include到C++项目

## 🚀 使用方法

### 在C++项目中集成

1. 下载ONNX Runtime:
   - https://github.com/microsoft/onnxruntime/releases
   - 选择: onnxruntime-win-x64-1.17.0.zip

2. 复制文件到项目:
```
YourProject/
├── ONNX_Runtime/
│   ├── include/
│   ├── lib/
│   └── bin/
├── models/
│   └── lstm_model.onnx
└── AI_Inference/
    └── NormalizationParams.h
```

3. VS2019配置:
   - 包含目录: $(ProjectDir)ONNX_Runtime\\include
   - 库目录: $(ProjectDir)ONNX_Runtime\\lib
   - 链接器: onnxruntime.lib

4. 复制DLL:
   - 将onnxruntime.dll复制到exe目录

## 📊 模型信息

- **窗口长度**: {LOOK_BACK}
- **特征数量**: {len(scaler_x.scale_)}
- **输入形状**: (batch_size, {LOOK_BACK}, {len(scaler_x.scale_)})
- **输出形状**: (batch_size, 1)
- **数据类型**: float32

## 🔧 使用示例

```cpp
#include "NormalizationParams.h"
#include <onnxruntime_cxx_api.h>

// 初始化
Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "Model");
Ort::Session session(env, L"lstm_model.onnx", Ort::SessionOptions{{}});

// 推理
std::vector<float> raw_data = {{...}}; // {len(scaler_x.scale_)}个特征
std::vector<float> normalized_data;
AIModel::NormalizeInput(raw_data, normalized_data);

// ... 创建输入张量并运行推理 ...

float output = AIModel::DenormalizeOutput(prediction);
```

## 📝 注意事项

1. 输入数据必须按照训练时的特征顺序
2. 必须使用归一化参数预处理数据
3. 输出需要反归一化才是真实温度值
"""
    
    readme_path = os.path.join(OUTPUT_DIR, 'README_部署说明.md')
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(readme_content)
    
    print(f"✅ 部署说明已保存: {readme_path}")
    
    # 完成
    print("\\n" + "="*70)
    print("✅ 所有文件生成完成！")
    print("="*70)
    print(f"\\n📁 输出目录: {OUTPUT_DIR}")
    print("\\n📦 生成的文件:")
    print("  1. lstm_model.onnx          - ONNX模型文件")
    print("  2. NormalizationParams.h    - C++归一化参数头文件")
    print("  3. README_部署说明.md       - 集成指南")
    
    # 提供数采软件集成路径建议
    print("\\n" + "="*70)
    print("📋 下一步：集成到数采软件")
    print("="*70)
    
    # 查找数采软件项目目录
    possible_targets = [
        # 新解压的数采软件（优先）
        os.path.join(PROJECT_ROOT, '数采软件添加逻辑版', 'AlgorControl-Micca902-GPG-PowCtrl', 'AD_Capture'),
        # 旧版数采软件（备用）
        os.path.join(PROJECT_ROOT, '数采软件添加逻辑版_v1.0', 'AlgorControl-Micca902-GPG-PowCtrl', 'AD_Capture'),
        os.path.join(PROJECT_ROOT, '数采软件', 'AlgorControl-Micca902-GPG-PowCtrl', 'AD_Capture'),
        # 其他可能的位置
        os.path.join(PROJECT_ROOT, 'AD_Capture')
    ]
    
    target_found = None
    for target in possible_targets:
        if os.path.exists(target):
            target_found = target
            break
    
    if target_found:
        print(f"\\n✅ 检测到数采软件项目: {target_found}")
        print("\\n推荐操作步骤:")
        print("\\n1. 复制ONNX模型文件:")
        print(f"   从: {os.path.join(OUTPUT_DIR, 'lstm_model.onnx')}")
        print(f"   到: {os.path.join(target_found, 'models', 'lstm_model.onnx')}")
        
        print("\\n2. 复制归一化参数头文件:")
        print(f"   从: {os.path.join(OUTPUT_DIR, 'NormalizationParams.h')}")
        print(f"   到: {os.path.join(target_found, 'AI_Inference', 'NormalizationParams.h')}")
        
        print("\\n3. 复制推理引擎代码:")
        inference_src = os.path.join(PROJECT_ROOT, '数采软件集成代码ONNX版本')
        if os.path.exists(inference_src):
            print(f"   从: {inference_src}")
            print(f"        - InferenceEngine.h")
            print(f"        - InferenceEngine.cpp")
            print(f"   到: {os.path.join(target_found, 'AI_Inference', '')}")
    else:
        print("\\n⚠️ 未检测到数采软件项目目录")
        print("   请手动将文件复制到您的VS2019项目中")
    
    print("\\n4. 详细集成步骤请参考:")
    integration_guide = os.path.join(PROJECT_ROOT, '【操作指南】ONNX集成步骤.md')
    if os.path.exists(integration_guide):
        print(f"   {integration_guide}")
    else:
        print("   README_部署说明.md")
    
    print("\\n" + "="*70)

if __name__ == "__main__":
    if not check_paths():
        sys.exit(1)
    
    main()
