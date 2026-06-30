# -*- coding: utf-8 -*-
"""
残差标签 + 相对状态特征版 LSTM 特征工程脚本
版本：V4.6

目标：
1. 不再直接预测绝对面板温度 Target_Panel
2. 改为预测残差标签：Target_Delta_S1 = Target_Panel - S1
3. 在保留当前轻量部署思路的前提下，把一部分“高阶形态统计量”替换为
   更直接、更稳定、更符合物理直觉的相对状态特征
4. 输出训练脚本可直接读取的 csv
5. 增加可视化验证功能，自动生成部分样本的 HTML 报告

说明：
- 本脚本默认输出列中同时保留：
  * Sample_ID
  * 14 个输入特征
  * Target_Panel（便于人工核查）
  * Target_Delta_S1（新训练标签）
- 后续训练脚本只需要把 target_col 从 Target_Panel 改成 Target_Delta_S1 即可。
"""

import glob
import logging
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    print("正在安装可视化依赖库 plotly ...")
    os.system('pip install plotly')
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LSTMFeatureGenResidual14:
    def __init__(self, input_dir, output_dir):
        self.input_dir = input_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # 14 维新特征：
        # 1) 绝对热状态锚点：保留当前系统所处温度水平
        # 2) 相对温升：降低环境/季节基线偏移影响
        # 3) 空间温差：增强锅具材质/热扩散状态辨识
        # 4) 动态速度：恢复升温/回落阶段信息
        # 5) 功率历史：保留驱动力与短期热量积累
        self.fixed_features = [
            'S1',
            'S7',
            'S_Median',
            'Center_Temp',
            'S1_Rise',
            'S7_Rise',
            'S1_minus_S7',
            'Phy_Ring_Std',
            'Power',
            'Power_Delta',
            'Power_RollingSum_60s',
            'S1_Speed_10s',
            'S7_Speed_10s',
            'S1_mean_10s'
        ]

    def load_and_preprocess(self, file_path):
        """读取原始 CSV，并完成基础温度通道对齐。"""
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

            center_sensor_col = next((c for c in temp_cols if 'AD7' in c), None)

            # 传感器按温度从高到低排序，得到 S1 ... S7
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

    def calculate_residual_features(self, df):
        """计算 14 维相对状态特征，并生成残差标签。"""
        if df is None or df.empty:
            return None

        feat = df.copy()
        sensor_cols = [c for c in feat.columns if c.startswith('S') and len(c) <= 2]
        ring_cols = [c for c in sensor_cols if c != 'S1']

        # 基础统计
        feat['S_Median'] = feat[sensor_cols].median(axis=1)

        # 以样本起始前 10 秒均值作为热基线，构造相对温升
        base_s1 = feat['S1'].iloc[:10].mean() if len(feat) >= 10 else feat['S1'].iloc[0]
        base_s7 = feat['S7'].iloc[:10].mean() if len(feat) >= 10 else feat['S7'].iloc[0]

        feat['S1_Rise'] = feat['S1'] - base_s1
        feat['S7_Rise'] = feat['S7'] - base_s7

        # 更直接的空间温差特征
        feat['S1_minus_S7'] = feat['S1'] - feat['S7']

        if ring_cols:
            feat['Phy_Ring_Std'] = feat[ring_cols].std(axis=1).fillna(0)
        else:
            feat['Phy_Ring_Std'] = 0

        # 功率相关特征
        feat['Power_Delta'] = feat['Power'].diff().fillna(0)
        feat['Power_RollingSum_60s'] = feat['Power'].rolling(window=60, min_periods=1).sum().fillna(0)

        # 动态速度特征（恢复对升温/回落阶段的辨识能力）
        feat['S1_Speed_10s'] = feat['S1'].diff(periods=10).fillna(0)
        feat['S7_Speed_10s'] = feat['S7'].diff(periods=10).fillna(0)
        feat['S1_mean_10s'] = feat['S1'].rolling(window=10, min_periods=1).mean().fillna(0)

        # 新残差标签：面板温度相对 S1 的温差
        feat['Target_Delta_S1'] = feat['Target_Panel'] - feat['S1']

        # 列兜底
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

            df_feat = self.calculate_residual_features(df_pre)
            if df_feat is None or df_feat.empty:
                return

            plot_cols = self.fixed_features + ['Target_Panel', 'Target_Delta_S1']

            scaler = StandardScaler()
            df_scaled = pd.DataFrame(
                scaler.fit_transform(df_feat[plot_cols]),
                columns=plot_cols,
                index=df_feat.index
            )

            fig = make_subplots(
                rows=2,
                cols=1,
                subplot_titles=["特征与标签趋势对比 (标准化)", "原始温度与残差标签"],
                vertical_spacing=0.1
            )

            for col in plot_cols:
                is_target = col in ['Target_Panel', 'Target_Delta_S1']
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_scaled[col],
                        name=f"{col}(Std)",
                        line=dict(width=3 if is_target else 1),
                        opacity=1.0 if is_target else 0.7
                    ),
                    row=1,
                    col=1
                )

            if 'Target_Panel' in df_feat.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_feat['Target_Panel'],
                        name="面板温度(原始)",
                        line=dict(color='red', width=2)
                    ),
                    row=2,
                    col=1
                )

            if 'S1' in df_feat.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_feat['S1'],
                        name="S1(原始)",
                        line=dict(color='green', width=2)
                    ),
                    row=2,
                    col=1
                )

            if 'Target_Delta_S1' in df_feat.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_feat['Target_Delta_S1'],
                        name="残差标签(原始)",
                        line=dict(color='blue', dash='dot')
                    ),
                    row=2,
                    col=1
                )

            fig.update_layout(height=850, title_text=f"残差特征分析报告: {os.path.basename(file_path)}")
            output_html = os.path.join(self.output_dir, f"Viz_{os.path.basename(file_path)}.html")
            fig.write_html(output_html)
            logger.info(f"可视化报告已保存: {output_html}")

        except Exception as e:
            logger.error(f"可视化失败 {file_path}: {e}")

    def run(self):
        logger.info(f"开始提取残差标签特征。输入目录: {self.input_dir}")
        all_features = []
        file_list = glob.glob(os.path.join(self.input_dir, "*.csv"))

        if not file_list:
            logger.warning("未找到任何 CSV 文件，请检查输入路径。")
            return

        for idx, file_path in enumerate(file_list):
            logger.info(f"处理 [{idx + 1}/{len(file_list)}]: {os.path.basename(file_path)}")
            df_base = self.load_and_preprocess(file_path)
            df_features = self.calculate_residual_features(df_base)

            if df_features is not None and not df_features.empty:
                all_features.append(df_features)

        if all_features:
            final_df = pd.concat(all_features, ignore_index=True)
            out_file = os.path.join(self.output_dir, "lstm_training_data_residual.csv")
            final_df.to_csv(out_file, index=False, encoding='utf-8-sig')

            logger.info(f"特征提取完成，共生成 {len(final_df)} 行数据。已保存至: {out_file}")
            logger.info("\n=== 最终特征列表 (14维) ===")
            for i, col in enumerate(self.fixed_features, start=1):
                logger.info(f"{i:2d}. {col}")
            logger.info("\n=== 标签列 ===")
            logger.info("Target_Panel      -> 原始绝对面板温度（仅用于核查）")
            logger.info("Target_Delta_S1   -> 新训练标签 = Target_Panel - S1")

            with open(os.path.join(self.output_dir, "fixed_features_list_residual.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(self.fixed_features))

            for fpath in file_list[:3]:
                self.visualize_verification(fpath)
        else:
            logger.error("所有文件处理失败或未生成有效特征。")


if __name__ == "__main__":
    INPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\长样本"
    OUTPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\数据汇总-副本2\切割结果\长样本\特征0416_残差版"

    gen = LSTMFeatureGenResidual14(INPUT_DIR, OUTPUT_DIR)
    gen.run()
