# -*- coding: utf-8 -*-
"""
新版 LSTM 特征工程脚本 (Direct Generation - Relative & Differential Features)
版本：V4.2 (相对温升+功率差分抗环境干扰版)

功能：读取原始数据 -> 计算包含相对温差、时间差分、历史热量累积的抗干扰特征 -> 输出训练数据
核心改进：
1. 移除绝对温度和绝对累计热量，避免不同初始室温/不同长短周期导致的Baseline漂移。
2. 引入相对温升 (Temp_Rise) 和 温度导数 (Temp_Speed)。
3. 严格遵循因果滤波，不允许任何 center=True 的操作。
"""

import pandas as pd
import numpy as np
import os
import glob
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class LSTMFeatureGenRelative:
    def __init__(self, input_dir, output_dir):
        self.input_dir = input_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # === 核心 14 维抗干烧/抗泛化崩溃特征 ===
        self.fixed_features = [
            # 1. 相对温升特征 (抛弃绝对温度，对抗室温/季节变化)
            'S1_Rise',               # S1 当前与起始点的温升
            'Center_Temp_Rise',      # 中心温度与起始点的温升
            'S_Median_Rise',         # 中位数温度的温升
            'S4_Rise',               # S4 温度的温升
            
            # 2. 差分与速度特征 (对抗不同的升温阶段误判)
            'S1_Speed_10s',          # S1 过去 10 秒的温升速度
            'Center_Speed_10s',      # 中心温度过去 10 秒的温升速度
            
            # 3. 空间形态与异常分布特征 (依然保留，用于捕捉偏心或局部干烧)
            'Phy_Shape_Kurtosis',    # 温度分布峰度
            'Phy_Shape_Skew',        # 温度分布偏度
            'Phy_Geo_OffCenter',     # 偏心度 (S1 - Center)
            'Phy_Ring_Std',          # 环温标准差
            'Phy_Center_Ring_Ratio', # 中心环温比
            
            # 4. 功率与热量动力特征
            'Power',                 # 当前绝对功率
            'Power_Delta',           # 功率突变 (一阶导数)
            'Power_RollingSum_60s'   # 过去 60 秒的滑动热量累积 (替代全局 CumSum 避免时间序列过长导致的漂移)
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
            processed_df['Sample_ID'] = os.path.basename(file_path).replace('.csv', '')
            
            return processed_df
        except Exception as e:
            logger.error(f"处理文件出错 {file_path}: {e}")
            return None

    def calculate_relative_features(self, df):
        """计算修正后的 14 个抗干扰物理特征"""
        if df is None or df.empty:
            return None
            
        feat = df.copy()
        sensor_cols = [c for c in feat.columns if c.startswith('S') and len(c) <= 2]
        ring_cols = [c for c in sensor_cols if c != 'S1']
        
        # 获取开机时的初始温度（使用前10个点的均值作为稳态Baseline）
        base_s1 = feat['S1'].iloc[:10].mean() if len(feat) >= 10 else feat['S1'].iloc[0]
        base_center = feat['Center_Temp'].iloc[:10].mean() if len(feat) >= 10 else feat['Center_Temp'].iloc[0]
        base_s4 = feat['S4'].iloc[:10].mean() if len(feat) >= 10 else feat['S4'].iloc[0]
        
        feat['S_Median'] = feat[sensor_cols].median(axis=1)
        base_median = feat['S_Median'].iloc[:10].mean() if len(feat) >= 10 else feat['S_Median'].iloc[0]
        
        # --- 1. 相对温升特征 ---
        feat['S1_Rise'] = feat['S1'] - base_s1
        feat['Center_Temp_Rise'] = feat['Center_Temp'] - base_center
        feat['S_Median_Rise'] = feat['S_Median'] - base_median
        feat['S4_Rise'] = feat['S4'] - base_s4

        # --- 2. 功率特征 ---
        feat['Power_Delta'] = feat['Power'].diff().fillna(0)
        # 用过去 60 秒 (假设 1 秒 1 个点) 的局部热量累积，替代全局 CumSum
        feat['Power_RollingSum_60s'] = feat['Power'].rolling(window=60, min_periods=1).sum().fillna(0)

        # --- 3. 速度/导数特征 ---
        # 计算 10 秒的温升差值（严格因果）
        feat['S1_Speed_10s'] = feat['S1'].diff(periods=10).fillna(0)
        feat['Center_Speed_10s'] = feat['Center_Temp'].diff(periods=10).fillna(0)

        # --- 4. 形态学特征 (平滑去毛刺) ---
        raw_kurtosis = feat[sensor_cols].kurt(axis=1).fillna(0)
        raw_skew = feat[sensor_cols].skew(axis=1).fillna(0)
        
        feat['Phy_Shape_Kurtosis'] = raw_kurtosis.rolling(window=5, min_periods=1).mean().fillna(0)
        feat['Phy_Shape_Skew'] = raw_skew.rolling(window=5, min_periods=1).mean().fillna(0)
        feat['Phy_Geo_OffCenter'] = (feat['S1'] - feat['Center_Temp']).fillna(0)
        
        if ring_cols:
            feat['Phy_Ring_Std'] = feat[ring_cols].std(axis=1).fillna(0)
            feat['Phy_Center_Ring_Ratio'] = feat['S1'] / (feat[ring_cols].mean(axis=1) + 1.0)
        else:
            feat['Phy_Ring_Std'] = 0
            feat['Phy_Center_Ring_Ratio'] = 0

        # 安全检查，补充缺失列
        for col in self.fixed_features:
            if col not in feat.columns:
                feat[col] = 0
                
        final_cols = ['Sample_ID'] + self.fixed_features + ['Target_Panel']
        return feat[final_cols].fillna(0)

    def run(self):
        logger.info(f"开始提取 14维相对抗泛化特征。输入目录: {self.input_dir}")
        all_features = []
        file_list = glob.glob(os.path.join(self.input_dir, "*.csv"))
        
        if not file_list:
            logger.warning("未找到任何 CSV 文件！请检查路径。")
            return

        for idx, file_path in enumerate(file_list):
            logger.info(f"处理 [{idx+1}/{len(file_list)}]: {os.path.basename(file_path)}")
            df_base = self.load_and_preprocess(file_path)
            df_features = self.calculate_relative_features(df_base)
            
            if df_features is not None and not df_features.empty:
                all_features.append(df_features)

        if all_features:
            final_df = pd.concat(all_features, ignore_index=True)
            out_file = os.path.join(self.output_dir, "lstm_training_data_relative.csv")
            final_df.to_csv(out_file, index=False, encoding='utf-8-sig')
            logger.info(f"特征提取完成！共生成 {len(final_df)} 行数据。已保存至: {out_file}")
            
            logger.info("\n=== 最终特征列表 (14维) ===")
            for i, col in enumerate(self.fixed_features):
                logger.info(f"{i+1:2d}. {col}")
        else:
            logger.error("所有文件处理失败或未生成有效特征。")

if __name__ == "__main__":
    INPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\数据汇总-副本2\切割结果\长样本"
    OUTPUT_DIR = r"F:\温度模型\面板温度实验数据汇总\数据汇总-副本2\切割结果\长样本\特征_相对"
    
    gen = LSTMFeatureGenRelative(INPUT_DIR, OUTPUT_DIR)
    gen.run()
