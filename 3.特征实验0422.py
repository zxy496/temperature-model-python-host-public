# -*- coding: utf-8 -*-
"""
极简特征对照实验版
版本：V5.0-Minimal (0422实验版)

核心理念（批判性反思）：
1. 停止追求"手工动态特征"（差分/斜率）—— 它们引入的是噪声，不是信号
2. 相信LSTM的序列学习能力 —— 60步的历史已经包含了所有动态信息
3. 只保留最稳定、最有物理意义的特征：
   - 绝对状态：当前温度
   - 空间关系：传感器之间的相对差异
   - 累积变化：相对初始状态的总体变化
   - 功率输入：平滑后的功率（去噪）

实验假设：
   如果这个10特征版本和之前的14/16特征版本效果相当甚至更好，
   说明"手工动态特征"（如diff、斜率、Power_Temp_Mismatch等）是伪需求。

特征清单（10维）：
   1. S1              - 最高温（绝对状态）
   2. S7              - 最低温（绝对状态）
   3. S_Median        - 中位温（绝对状态，比S1更稳定）
   4. Center_Temp     - 中心温度（物理传感器）
   5. S1_minus_S7     - 温度梯度（空间分布）
   6. S1_minus_Center - 最高点与中心差（空间分布）
   7. Power           - 即时功率
   8. Power_RollingMean_30s - 功率平滑（降噪）
   9. S1_Rise         - S1累积温升（相对初始，单调累积）
   10. S_Median_Rise  - 中位温累积温升（相对初始，更稳定）

去掉的特征（与0418对比）：
   ❌ Center_minus_S7 - 冗余（可由S1_minus_S7和S1_minus_Center推断）
   ❌ Phy_Ring_Std - 空间波动度（信息增益可能不大）
   ❌ Power_RollingSum_60s - 累积功率（可能滞后）
   ❌ Power_RollingStd_30s - 功率波动（噪声源）
   ❌ Center_Temp_Rise - 与S1_Rise高度相关

标签：
   Target_Delta_S1 = Target_Panel - S1 （残差学习）
"""

import os
import glob
import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    print("正在安装 plotly ...")
    os.system("pip install plotly")
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class LSTMFeatureGenMinimal:
    """极简特征生成器 - 对照实验版"""
    
    def __init__(self, input_dir, output_dir):
        self.input_dir = input_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # ===== 极简 10 维特征 =====
        self.fixed_features = [
            # --- 绝对热状态（4个）---
            'S1',           # 最高温
            'S7',           # 最低温
            'S_Median',     # 中位温（比S1稳定）
            'Center_Temp',  # 中心物理传感器

            # --- 空间关系（2个）---
            'S1_minus_S7',      # 最大温度梯度
            'S1_minus_Center',  # 最高点与中心差

            # --- 功率驱动（2个）---
            'Power',                  # 即时功率
            'Power_RollingMean_30s',  # 平滑功率（降噪）

            # --- 累积温升（2个）---
            'S1_Rise',        # S1相对初始的累积升温
            'S_Median_Rise'   # 中位温相对初始的累积升温（更稳定）
        ]

    def load_and_preprocess(self, file_path):
        """读取原始 CSV，并做基础空间对齐。"""
        try:
            try:
                df = pd.read_csv(file_path, encoding='utf-8-sig')
            except Exception:
                df = pd.read_csv(file_path, encoding='gbk')

            temp_cols = [c for c in df.columns if '滤波' in c and '温度' in c and 'AD' in c]
            power_col = next((c for c in df.columns if '功率' in c), None)
            target_col = '面板温度'

            if not temp_cols or target_col not in df.columns:
                logger.warning(f"跳过文件（缺少必要列）: {file_path}")
                return None

            # 中心物理传感器优先使用 AD7
            center_sensor_col = next((c for c in temp_cols if 'AD7' in c), None)

            # 传感器排序：S1=最高温 ... S7=最低温
            temp_matrix = df[temp_cols].values
            sorted_matrix = np.sort(temp_matrix, axis=1)[:, ::-1]

            processed_df = pd.DataFrame()
            for i in range(sorted_matrix.shape[1]):
                processed_df[f'S{i+1}'] = sorted_matrix[:, i]

            processed_df['Power'] = pd.to_numeric(df[power_col], errors='coerce').fillna(0) if power_col else 0

            if center_sensor_col:
                processed_df['Center_Temp'] = pd.to_numeric(df[center_sensor_col], errors='coerce')
            else:
                center_idx = min(len(temp_cols) // 2 + 1, sorted_matrix.shape[1])
                processed_df['Center_Temp'] = processed_df[f'S{center_idx}']

            processed_df['Target_Panel'] = pd.to_numeric(df[target_col], errors='coerce')
            processed_df['Sample_ID'] = os.path.basename(file_path).split('.')[0]

            processed_df = processed_df.replace([np.inf, -np.inf], np.nan).dropna()
            if processed_df.empty:
                return None

            return processed_df

        except Exception as e:
            logger.error(f"文件读取失败 {file_path}: {e}")
            return None

    def calculate_features(self, df):
        """计算极简 10 维特征 + 残差标签。"""
        if df is None or df.empty:
            return None

        feat = df.copy()
        sensor_cols = [c for c in feat.columns if c.startswith('S') and len(c) <= 2]

        # ===== 1. 绝对热状态 =====
        feat['S_Median'] = feat[sensor_cols].median(axis=1)

        # ===== 2. 空间关系（只保留最关键的2个）=====
        feat['S1_minus_S7'] = feat['S1'] - feat['S7']
        feat['S1_minus_Center'] = feat['S1'] - feat['Center_Temp']

        # ===== 3. 功率驱动（只保留平滑功率，去掉累积和波动）=====
        feat['Power_RollingMean_30s'] = feat['Power'].rolling(window=30, min_periods=1).mean().fillna(0)

        # ===== 4. 累积温升（相对初始状态的总体变化，不是瞬时差分）=====
        # 使用样本前 10 个点均值作为初始热基线
        base_s1 = feat['S1'].iloc[:10].mean() if len(feat) >= 10 else feat['S1'].iloc[0]
        base_median = feat['S_Median'].iloc[:10].mean() if len(feat) >= 10 else feat['S_Median'].iloc[0]

        feat['S1_Rise'] = feat['S1'] - base_s1
        feat['S_Median_Rise'] = feat['S_Median'] - base_median

        # ===== 残差标签 =====
        feat['Target_Delta_S1'] = feat['Target_Panel'] - feat['S1']

        # 缺列兜底
        for col in self.fixed_features:
            if col not in feat.columns:
                feat[col] = 0

        final_cols = ['Sample_ID'] + self.fixed_features + ['Target_Panel', 'Target_Delta_S1']
        return feat[final_cols].fillna(0)

    def visualize_verification(self, file_path):
        """生成交互式 HTML 可视化验证报告。"""
        try:
            df_pre = self.load_and_preprocess(file_path)
            if df_pre is None:
                return

            df_feat = self.calculate_features(df_pre)
            if df_feat is None or df_feat.empty:
                return

            target_cols = [c for c in ['Target_Panel', 'Target_Delta_S1'] if c in df_feat.columns]
            plot_cols = self.fixed_features + target_cols

            scaler = StandardScaler()
            df_scaled = pd.DataFrame(
                scaler.fit_transform(df_feat[plot_cols]),
                columns=plot_cols,
                index=df_feat.index
            )

            fig = make_subplots(
                rows=2,
                cols=1,
                subplot_titles=["特征与标签趋势对比 (标准化)", "原始温度与残差"],
                vertical_spacing=0.1
            )

            # 上图：标准化后的趋势
            for col in plot_cols:
                is_target = col in target_cols
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_scaled[col],
                        name=f"{col}(Std)",
                        line=dict(width=3 if is_target else 1),
                        opacity=1.0 if is_target else 0.7
                    ),
                    row=1, col=1
                )

            # 下图：原始值
            if 'Target_Panel' in df_feat.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_feat['Target_Panel'],
                        name="面板温度(原始)",
                        line=dict(color='red', width=2)
                    ),
                    row=2, col=1
                )
            if 'S1' in df_feat.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_feat['S1'],
                        name="S1(原始)",
                        line=dict(color='green', width=2)
                    ),
                    row=2, col=1
                )
            if 'S_Median' in df_feat.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_feat['S_Median'],
                        name="S_Median(原始)",
                        line=dict(color='blue', width=1.5, dash='dot')
                    ),
                    row=2, col=1
                )
            if 'Target_Delta_S1' in df_feat.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_feat['Target_Delta_S1'],
                        name="残差标签(原始)",
                        line=dict(color='orange', dash='dash')
                    ),
                    row=2, col=1
                )

            fig.update_layout(
                height=850,
                title_text=f"分析报告 (V5.0-极简实验版): {os.path.basename(file_path)}"
            )

            output_html = os.path.join(self.output_dir, f"Viz_{os.path.basename(file_path)}.html")
            fig.write_html(output_html)
            logger.info(f"可视化报告已保存: {output_html}")

        except Exception as e:
            logger.error(f"可视化失败 {file_path}: {e}")

    def run(self):
        print("=" * 70)
        print("   极简特征对照实验版 (V5.0-Minimal)")
        print("=" * 70)
        print(f"  |-- 输入目录: {self.input_dir}")
        print(f"  |-- 目标特征数: {len(self.fixed_features)} 个（从14减到10）")
        print(f"  |-- 实验目标:")
        print(f"      ✅ 验证LSTM是否能从序列中自动学习动态")
        print(f"      ✅ 测试是否需要手工差分/斜率特征")
        print(f"      ✅ 追求最大稳定性，避免噪声污染")
        print(f"  |-- 核心特征:")
        print(f"      - 绝对状态: S1, S7, S_Median, Center_Temp")
        print(f"      - 空间关系: S1_minus_S7, S1_minus_Center")
        print(f"      - 功率: Power, Power_RollingMean_30s")
        print(f"      - 累积温升: S1_Rise, S_Median_Rise")
        print(f"  |-- 去掉的噪声源:")
        print(f"      ❌ 所有差分特征（diff）")
        print(f"      ❌ 所有斜率特征")
        print(f"      ❌ Power_RollingSum_60s（累积，可能滞后）")
        print(f"      ❌ Power_RollingStd_30s（波动，噪声源）")
        print(f"      ❌ Phy_Ring_Std（空间波动，信息增益小）")
        print(f"  |-- 标签: Target_Delta_S1 = Target_Panel - S1")
        print("=" * 70)
        print()

        csv_files = glob.glob(os.path.join(self.input_dir, "*.csv"))
        all_data = []

        for i, f in enumerate(csv_files):
            if i % 10 == 0:
                print(f"  |-- 处理进度: {i}/{len(csv_files)}")

            df_pre = self.load_and_preprocess(f)
            if df_pre is not None:
                df_feat = self.calculate_features(df_pre)
                if df_feat is not None and not df_feat.empty:
                    all_data.append(df_feat)

        if all_data:
            full_df = pd.concat(all_data, ignore_index=True)
            out_path = os.path.join(self.output_dir, "lstm_training_data_residual.csv")
            full_df.to_csv(out_path, index=False, encoding='utf-8-sig')

            print("-" * 70)
            print(f">>> 成功生成训练数据: {out_path}")
            print(f">>> 数据形状: {full_df.shape}")
            print(f">>> 特征列表: {self.fixed_features}")
            print("-" * 70)
            print("\n【对照实验说明】")
            print("请用这个10特征数据训练模型，对比之前的14/16特征版本：")
            print("  - 如果效果相当或更好 → 说明手工动态特征是伪需求")
            print("  - 如果效果明显变差 → 说明某些被去掉的特征有价值")
            print("  - 重点观察可视化中是否还有噪声尖峰")
            print("-" * 70)

            with open(os.path.join(self.output_dir, "fixed_features_list_residual.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(self.fixed_features))

            # 生成前3个样本的可视化报告
            for f in csv_files[:3]:
                self.visualize_verification(f)
        else:
            print(">>> 错误: 未能生成任何数据，请检查输入目录")


if __name__ == "__main__":
    INPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\长样本"
    OUTPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\长样本\特征实验0422_极简10维"

    generator = LSTMFeatureGenMinimal(INPUT_DIR, OUTPUT_DIR)
    generator.run()