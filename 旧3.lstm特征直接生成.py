# -*- coding: utf-8 -*-
"""
新版 LSTM 特征工程脚本 (Direct Generation - 14 Golden Features)
版本：V3.0 (14维物理完全体)
功能：读取原始数据 -> 计算 14 个"黄金特征" -> 输出训练数据
变更：新增 Power 和 Power_Delta，构成完整的输入-响应闭环。
"""

import pandas as pd
import numpy as np
import os
import glob
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class LSTMDirectFeatureGen:
    def __init__(self, input_dir, output_dir):
        self.input_dir = input_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # === 定义最终锁定的黄金特征列表 (14个) ===
        # 14维 = 12个基础物理场 + 2个强迫力算子
        self.fixed_features = [
            # [A] 强迫力算子 (2个) - 系统的"油门"
            'Power',             # 瞬时功率 (直接输入)
            'Power_Delta',       # 功率突变 (操作意图，如突然关火)

            # [B] 物理压舱石 (4个) - 决定温度基本盘
            'Power_CumSum',      # 能量总积分 (绝对地基)
            'S_Mean',            # 全场均温 (抗噪)
            'S3',                # 中间环温度 (稳健观测点)
            'S_Median',          # 全场中位数 (抗单点故障)
            
            # [C] 核心形态特征 (3个) - 描述锅具热场形状
            'Phy_Geo_OffCenter', # 偏心度 (统计偏度)
            'Phy_Shape_Kurtosis',# 峰度 (热场尖锐程度)
            'S1_slope_10s',      # 最高温升温速率 (动力学核心)
            
            # [D] 黄金交互特征 (5个) - 纯乘法/安全交互，连接电流与温度
            'Inter3_Mult_Phy_Geo_OffCenter_Current_sum_30s_S_Mean', # 偏心高能加热
            'Inter3_Mult_Phy_Ring_Std_Current_sum_30s_S1',          # 鼓包高能加热
            'Inter2_Mult_S7_x_Phy_Center_Ring_Ratio',               # 边缘热脱节 (安全版)
            'Inter2_Mult_S_Mean_x_Current_sum',                     # 简单能量响应
            'Inter2_Mult_S1_slope_10s_x_Phy_Geo_OffCenter'          # 动态偏心响应
        ]

    def load_and_preprocess(self, file_path):
        """
        读取并执行基础空间对齐
        """
        try:
            try:
                df = pd.read_csv(file_path, encoding='utf-8-sig')
            except:
                df = pd.read_csv(file_path, encoding='gbk')
            
            # 识别关键列
            temp_cols = [c for c in df.columns if '滤波' in c and '温度' in c and 'AD' in c]
            power_col = next((c for c in df.columns if '功率' in c), None)
            current_col = next((c for c in df.columns if '电流' in c), None)
            target_col = '面板温度'
            
            if not temp_cols or target_col not in df.columns:
                return None

            # 传感器排序 (S1=Max ... S7=Min)
            temp_matrix = df[temp_cols].values
            sorted_matrix = np.sort(temp_matrix, axis=1)[:, ::-1]
            
            processed_df = pd.DataFrame()
            for i in range(sorted_matrix.shape[1]):
                processed_df[f'S{i+1}'] = sorted_matrix[:, i]
            
            # 基础列
            processed_df['Power'] = df[power_col].fillna(0) if power_col else 0
            processed_df['Current'] = df[current_col].fillna(0) if current_col else 0
            processed_df['Target_Panel'] = df[target_col]
            
            # 添加样本标识
            processed_df['Sample_ID'] = os.path.basename(file_path).split('.')[0]
            
            return processed_df.dropna()
            
        except Exception as e:
            logger.error(f"文件读取失败 {file_path}: {e}")
            return None

    def calculate_fixed_features(self, df):
        """
        计算 14 个黄金特征
        """
        if df is None or df.empty: return None
        feat = df.copy()
        
        # 基础传感器列
        sensor_cols = [c for c in feat.columns if c.startswith('S') and len(c) <= 2] 
        ring_cols = [c for c in sensor_cols if c != 'S1']
        
        # --- 1. 强迫力算子 ---
        # Power 已存在
        feat['Power_Delta'] = feat['Power'].diff().fillna(0) # 功率突变

        # --- 2. 基础物理状态 ---
        feat['S_Mean'] = feat[sensor_cols].mean(axis=1)
        feat['S_Median'] = feat[sensor_cols].median(axis=1)
        if 'S3' not in feat.columns: feat['S3'] = 0
            
        # --- 3. 动力学与能量 ---
        feat['Power_CumSum'] = feat['Power'].cumsum().fillna(0)
        
        # 辅助变量: 电流积分 (30s窗口)
        w_long = 30
        feat['Current_sum_30s'] = feat['Current'].rolling(window=w_long, min_periods=1).sum().fillna(0)
        
        # 升温速率 (S1) - 窗口10s
        w_short = 10
        feat['S1_slope_10s'] = (feat['S1'] - feat['S1'].shift(w_short)) / w_short
        feat['S1_slope_10s'] = feat['S1_slope_10s'].fillna(0)

        # --- 4. 形态学特征 ---
        feat['Phy_Shape_Kurtosis'] = feat[sensor_cols].kurt(axis=1).fillna(0)
        feat['Phy_Geo_OffCenter'] = feat[sensor_cols].skew(axis=1).fillna(0) # 用偏度近似偏心
        
        if ring_cols:
            feat['Phy_Ring_Std'] = feat[ring_cols].std(axis=1).fillna(0)
        else:
            feat['Phy_Ring_Std'] = 0

        # 中间变量：中心-边缘比率 (安全版)
        feat['Phy_Center_Ring_Ratio'] = feat['S1'] / (feat['S7'] + 10.0)

        # --- 5. 交互特征 ---
        feat['Inter3_Mult_Phy_Geo_OffCenter_Current_sum_30s_S_Mean'] = \
            feat['Phy_Geo_OffCenter'] * feat['Current_sum_30s'] * feat['S_Mean']
            
        feat['Inter3_Mult_Phy_Ring_Std_Current_sum_30s_S1'] = \
            feat['Phy_Ring_Std'] * feat['Current_sum_30s'] * feat['S1']
            
        feat['Inter2_Mult_S7_x_Phy_Center_Ring_Ratio'] = \
            feat['S7'] * feat['Phy_Center_Ring_Ratio']
            
        feat['Inter2_Mult_S_Mean_x_Current_sum'] = \
            feat['S_Mean'] * feat['Current_sum_30s']
            
        feat['Inter2_Mult_S1_slope_10s_x_Phy_Geo_OffCenter'] = \
            feat['S1_slope_10s'] * feat['Phy_Geo_OffCenter']

        # --- 6. 清洗与输出 ---
        # 仅保留指定的 14 个特征
        for col in self.fixed_features:
            if col not in feat.columns:
                feat[col] = 0 
                
        # 最终列顺序
        final_cols = ['Sample_ID'] + self.fixed_features + ['Target_Panel']
        
        return feat[final_cols].fillna(0)

    def run(self):
        print(f">>> 启动极速特征生成 (14维完全体)")
        print(f"  |-- 输入目录: {self.input_dir}")
        print(f"  |-- 目标特征数: {len(self.fixed_features)} 个")
        
        csv_files = glob.glob(os.path.join(self.input_dir, "*.csv"))
        all_data = []
        
        for i, f in enumerate(csv_files):
            if i % 10 == 0: print(f"  |-- 处理进度: {i}/{len(csv_files)}")
            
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
            
            with open(os.path.join(self.output_dir, "fixed_features_list.txt"), "w") as f:
                f.write("\n".join(self.fixed_features))
        else:
            print(">>> 错误: 未能生成任何数据，请检查输入目录")

if __name__ == "__main__":
    INPUT_DIR = r"F:\温度模型\1.30删除全部问题数据"  # 修改为您的实际路径
    OUTPUT_DIR = r"F:\温度模型\1.30删除全部问题数据\特征工程"
    
    generator = LSTMDirectFeatureGen(INPUT_DIR, OUTPUT_DIR)
    generator.run()
