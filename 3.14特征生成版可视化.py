# -*- coding: utf-8 -*-
"""
新版 LSTM 特征工程脚本 (Direct Generation - Fixed 14 Features)
版本：V4.1 (固定14特征部署版)
功能：读取原始数据 -> 计算固定 14 个特征 -> 输出训练数据
说明：本版本不再进行自动特征筛选，直接输出人工筛选后的 14 个部署候选特征。
"""

import pandas as pd
import numpy as np
import os
import glob
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# 尝试导入 plotly 用于生成交互式网页
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    print("正在安装可视化依赖库 plotly ...")
    os.system('pip install plotly')
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LSTMDirectFeatureGenFixed14:
    def __init__(self, input_dir, output_dir):
        self.input_dir = input_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # === 固定部署候选特征列表（14个） ===
        self.fixed_features = [
            'S1',
            'S_Median',
            'S7',
            'Center_Temp',
            'S1_mean_10s',
            'Center_Temp_mean_10s',
            'Phy_Shape_Kurtosis',
            'Phy_Shape_Skew',
            'Phy_Geo_OffCenter',
            'Phy_Ring_Std',
            'Phy_Center_Ring_Ratio',
            'Power',
            'Power_Delta',
            'Power_CumSum'
        ]

    def load_and_preprocess(self, file_path):
        """读取并执行基础空间对齐"""
        try:
            try:
                df = pd.read_csv(file_path, encoding='utf-8-sig')
            except Exception:
                df = pd.read_csv(file_path, encoding='gbk')

            temp_cols = [c for c in df.columns if '滤波' in c and '温度' in c and 'AD' in c]
            power_col = next((c for c in df.columns if '功率' in c), None)
            target_col = '面板温度'

            if not temp_cols or target_col not in df.columns:
                return None

            center_sensor_col = next((c for c in temp_cols if 'AD7' in c), None)

            # 传感器排序 (S1=Max ... S7=Min)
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

            return processed_df.dropna()

        except Exception as e:
            logger.error(f"文件读取失败 {file_path}: {e}")
            return None

    def calculate_fixed_features(self, df):
        """计算固定 14 个特征"""
        if df is None or df.empty:
            return None

        feat = df.copy()

        sensor_cols = [c for c in feat.columns if c.startswith('S') and len(c) <= 2]
        ring_cols = [c for c in sensor_cols if c != 'S1']

        # --- 1. 基础统计与功率特征 ---
        feat['S_Median'] = feat[sensor_cols].median(axis=1)
        feat['Power_Delta'] = feat['Power'].diff().fillna(0)
        feat['Power_CumSum'] = feat['Power'].cumsum().fillna(0)

        # --- 1.1 新增平滑稳定温度特征 ---
        feat['S1_mean_10s'] = feat['S1'].rolling(window=15, min_periods=1).mean().fillna(0)
        feat['Center_Temp_mean_10s'] = feat['Center_Temp'].rolling(window=15, min_periods=1).mean().fillna(0)

      # --- 2. 形态学特征 ---
        raw_kurtosis = feat[sensor_cols].kurt(axis=1).fillna(0)
        raw_skew = feat[sensor_cols].skew(axis=1).fillna(0)

        # 对这两个高敏感特征做轻度平滑，减少毛刺
        feat['Phy_Shape_Kurtosis'] = raw_kurtosis.rolling(window=10, min_periods=1).mean().fillna(0)
        feat['Phy_Shape_Skew'] = raw_skew.rolling(window=10, min_periods=1).mean().fillna(0)
        
        feat['Phy_Geo_OffCenter'] = (feat['S1'] - feat['Center_Temp']).fillna(0)

        if ring_cols:
            feat['Phy_Ring_Std'] = feat[ring_cols].std(axis=1).fillna(0)
            feat['Phy_Center_Ring_Ratio'] = feat['S1'] / (feat[ring_cols].mean(axis=1) + 1.0)
        else:
            feat['Phy_Ring_Std'] = 0
            feat['Phy_Center_Ring_Ratio'] = 0

        for col in self.fixed_features:
            if col not in feat.columns:
                feat[col] = 0

        final_cols = ['Sample_ID'] + self.fixed_features + ['Target_Panel']
        return feat[final_cols].fillna(0)

    def visualize_verification(self, file_path):
        """生成交互式 HTML 可视化验证报告"""
        try:
            df_pre = self.load_and_preprocess(file_path)
            if df_pre is None:
                return

            df_feat = self.calculate_fixed_features(df_pre)
            if df_feat is None or df_feat.empty:
                return

            target_cols = [c for c in ['Target_Panel', 'Target_Bottom'] if c in df_feat.columns]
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
                subplot_titles=["特征与目标趋势对比 (标准化)", "原始温度数据"],
                vertical_spacing=0.1
            )

            for col in plot_cols:
                line_width = 3 if col in target_cols else 1
                opacity = 1.0 if col in target_cols else 0.7
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_scaled[col],
                        name=f"{col}(Std)",
                        line=dict(width=line_width),
                        opacity=opacity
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
            if 'Target_Bottom' in df_feat.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df_feat.index,
                        y=df_feat['Target_Bottom'],
                        name="锅底温度(原始)",
                        line=dict(color='black', dash='dot')
                    ),
                    row=2,
                    col=1
                )

            fig.update_layout(height=800, title_text=f"分析报告: {os.path.basename(file_path)}")
            output_html = os.path.join(self.output_dir, f"Viz_{os.path.basename(file_path)}.html")
            fig.write_html(output_html)
            logger.info(f"可视化报告已保存: {output_html}")

        except Exception as e:
            logger.error(f"可视化失败 {file_path}: {e}")

    def run(self):
        print(">>> 启动固定14特征直接生成")
        print(f"  |-- 输入目录: {self.input_dir}")
        print(f"  |-- 目标特征数: {len(self.fixed_features)} 个")

        csv_files = glob.glob(os.path.join(self.input_dir, "*.csv"))
        all_data = []

        for i, f in enumerate(csv_files):
            if i % 10 == 0:
                print(f"  |-- 处理进度: {i}/{len(csv_files)}")

            df_pre = self.load_and_preprocess(f)
            if df_pre is not None:
                df_feat = self.calculate_fixed_features(df_pre)
                if df_feat is not None:
                    all_data.append(df_feat)

        if all_data:
            full_df = pd.concat(all_data, ignore_index=True)
            out_path = os.path.join(self.output_dir, "lstm_training_data.csv")
            full_df.to_csv(out_path, index=False)

            print("-" * 50)
            print(f">>> 成功生成训练数据: {out_path}")
            print(f">>> 数据形状: {full_df.shape}")
            print(f">>> 包含特征: {self.fixed_features}")
            print("-" * 50)

            with open(os.path.join(self.output_dir, "fixed_features_list.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(self.fixed_features))

            for f in csv_files[:3]:
                self.visualize_verification(f)
        else:
            print(">>> 错误: 未能生成任何数据，请检查输入目录")


if __name__ == "__main__":
    INPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\数据汇总-副本2\切割结果\长样本"
    OUTPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\数据汇总-副本2\切割结果\长样本\特征"


    generator = LSTMDirectFeatureGenFixed14(INPUT_DIR, OUTPUT_DIR)
    generator.run()