# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os
import glob
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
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
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("feature_engineering.log", encoding='utf-8', mode='w'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class LSTMFeatureEngineer:
    """
    LSTM专用特征工程类 (物理机理增强版)
    核心理念：物理为体 (形态学/能量守恒)，数学为用 (时序统计/高维交互)
    """
    
    def __init__(self, output_dir):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        # 定义窗口大小：短(10s), 中(30s), 长(60s)
        self.windows = [10, 30, 60] 
        self.selected_features = []

    def load_and_preprocess(self, file_path):
        """加载并预处理单个文件"""
        try:
            # 尝试读取
            try:
                df = pd.read_csv(file_path, encoding='utf-8-sig')
            except:
                df = pd.read_csv(file_path, encoding='gbk')
            
            # 1. 识别关键列
            temp_cols = [c for c in df.columns if '滤波' in c and '温度' in c and 'AD' in c]
            power_col = next((c for c in df.columns if '功率' in c), None)
            current_col = next((c for c in df.columns if '电流' in c), None) # 识别电流

            print(f"  |-- [Data Check] 温度传感器={len(temp_cols)}个, 功率={'[√]' if power_col else '[x]'}, 电流={'[√]' if current_col else '[x]'}")
            
            # 尝试识别中心传感器 (通常是AD7，或者是几何中心的点)
            center_sensor_col = next((c for c in temp_cols if 'AD7' in c), None)

            target_col_panel = '面板温度'
            target_col_bottom = '锅底最高温度'
            
            if not temp_cols:
                logger.warning(f"文件 {os.path.basename(file_path)} 缺少滤波温度列，跳过")
                return None
            
            if target_col_panel not in df.columns:
                logger.warning(f"文件 {os.path.basename(file_path)} 缺少目标列，跳过")
                return None

            # 2. 传感器排序 (Spatial Invariance)
            # 解决锅具旋转导致的传感器位置变化问题，提取"场"的统计特性
            temp_matrix = df[temp_cols].values
            # 按行排序 (降序: S1=Max, ..., S7=Min)
            sorted_matrix = np.sort(temp_matrix, axis=1)[:, ::-1]
            
            processed_df = pd.DataFrame()
            
            # 重命名为 S1 (最高) 到 S7 (最低)
            for i in range(sorted_matrix.shape[1]):
                processed_df[f'S{i+1}'] = sorted_matrix[:, i]
            
            # 添加物理量
            processed_df['Power'] = df[power_col].fillna(0) if power_col else 0
            processed_df['Current'] = df[current_col].fillna(0) if current_col else 0
            
            # 保留中心传感器 (位置固定，不参与排序，用于判断偏心)
            if center_sensor_col:
                processed_df['Center_Temp'] = df[center_sensor_col]
            else:
                # 若无AD7，用中位数近似
                processed_df['Center_Temp'] = processed_df[f'S{len(temp_cols)//2 + 1}']

            processed_df['Target_Panel'] = df[target_col_panel]
            if target_col_bottom in df.columns:
                processed_df['Target_Bottom'] = df[target_col_bottom]
            
            # [新增] 添加原始文件名列 (去除路径和扩展名)
            filename = os.path.basename(file_path).split('.')[0]
            processed_df['Sample_ID'] = filename
                
            return processed_df.dropna()
            
        except Exception as e:
            logger.error(f"预处理文件 {file_path} 失败: {e}")
            return None

    def generate_features(self, df):
        """
        生成特征：物理机理深度提取 (Physical Mechanism Extraction)
        包含：热场形态学、能量动力学、电热耦合、时序趋势
        """
        if df is None or df.empty:
            return None
        
        feat = df.copy()
        
        # 基础列定义
        sensor_cols = [c for c in feat.columns if c.startswith('S') and len(c) <= 3 and c[1:].isdigit()]
        # 核心原子变量 (6个)
        atom_cols = ['S1', 'S7', 'S_Mean', 'Power', 'Current', 'Center_Temp'] 
        
        # ==========================================
        # 0. 基础统计量
        # ==========================================
        feat['S_Mean'] = feat[sensor_cols].mean(axis=1)
        feat['S_Median'] = feat[sensor_cols].median(axis=1)

        # [新增] 累计能量 (Energy) - 解决"长期加热不升温"检测
        # 物理意义：注入系统的总能量积分。对于判断干烧(能量大温度高)或热失控至关重要。
        if 'Power' in feat.columns:
            feat['Power_CumSum'] = feat['Power'].cumsum().fillna(0)

        # ==========================================
        # 1. 物理场形态特征 (Morphology) - Group 1 Candidates (4个)
        # ==========================================
        morph_features = []
        
        # [A] 孤峰系数
        if 'S1' in feat.columns and 'S2' in feat.columns:
            feat['Phy_S1_Prominence'] = feat['S1'] - feat['S2']
            morph_features.append('Phy_S1_Prominence')

        # [B] 热场尖锐度
        feat['Phy_Shape_Kurtosis'] = feat[sensor_cols].kurt(axis=1)
        feat['Phy_Shape_Skew'] = feat[sensor_cols].skew(axis=1)
        morph_features.extend(['Phy_Shape_Kurtosis', 'Phy_Shape_Skew'])
        
        # [C] 偏心热点标识
        feat['Phy_Geo_OffCenter'] = feat['S1'] - feat['Center_Temp']
        morph_features.append('Phy_Geo_OffCenter')

        # [D] 空间指纹 —— 斑驳感 (Spatial Patchiness) - 捕捉鼓包特征
        # 物理意义：平底锅周围温度一致，鼓包锅周围温度参差不齐(斑驳)。
        # S1~S7为排序后数据，S1为最高温，取 S2~S7 (非最高温区) 计算离散度
        ring_sensors = [c for c in sensor_cols if c != 'S1']
        if ring_sensors:
            # 环形非均匀度：数值越大，说明锅底接触越"斑驳"
            feat['Phy_Ring_Std'] = feat[ring_sensors].std(axis=1)
            # 环形极差：最热点与最冷点的断层
            feat['Phy_Ring_Range'] = feat[ring_sensors].max(axis=1) - feat[ring_sensors].min(axis=1)
            morph_features.extend(['Phy_Ring_Std', 'Phy_Ring_Range'])
            
            # 中心-边缘解耦度：最高温点是否"一枝独秀"且与周围脱节
            feat['Phy_Center_Ring_Ratio'] = feat['S1'] / (feat[ring_sensors].mean(axis=1) + 1.0)
            morph_features.append('Phy_Center_Ring_Ratio')

        # [E] 能量指纹 —— 瞬态热效率 (Instant Efficiency)
        if 'Power_CumSum' in feat.columns:
            # 单位能量带来的中心温升。鼓包锅热阻大，此值通常异常低。
            feat['Phy_Heating_Eff_Global'] = feat['S1'] / (feat['Power_CumSum'] + 1.0)
            morph_features.append('Phy_Heating_Eff_Global')

        # ==========================================
        # 2. 时序动力学特征 (Rolling Dynamics)
        # ==========================================
        # 策略：温度关注瞬态趋势(10s)，功率关注能量积累(30s)
        
        dynamics_features = []
        
        # 2.1 温度类原子特征 (关注: S1, S7, S_Mean, Center_Temp)
        temp_atoms_list = [c for c in ['S1', 'S7', 'S_Mean', 'Center_Temp'] if c in feat.columns]
        
        for col in temp_atoms_list:
            w = 10 # 设定 10s 灵敏窗口
            
            # (1) 均值 (Mean): 平滑后的瞬时值
            f_mean = f'{col}_mean_{w}s'
            feat[f_mean] = feat[col].rolling(window=w, min_periods=1).mean()
            
            # (2) 斜率 (Slope): 升温速率
            f_slope = f'{col}_slope_{w}s'
            # diff(w)/w 是标准的导数定义
            feat[f_slope] = (feat[col] - feat[col].shift(w)) / w
            
            # (3) 加速度 (Acc): 升温速率的变化率 (二阶导数)
            f_acc = f'{col}_acc_{w}s'
            feat[f_acc] = feat[f_slope].diff().fillna(0)
            
            # (4) 标准差 (Std): 波动率/稳定性
            f_std = f'{col}_std_{w}s'
            feat[f_std] = feat[col].rolling(window=w, min_periods=1).std().fillna(0)
            
            dynamics_features.extend([f_mean, f_slope, f_acc, f_std])

        # 2.2 功率/电流类原子特征 (关注: Power, Current)
        power_atoms_list = [c for c in ['Power', 'Current'] if c in feat.columns]
        
        for col in power_atoms_list:
            w = 30 # 设定 30s 能量积累窗口
            
            # (1) 累积和 (Sum): 代表一段时间内的总能量输入 (Energy Accumulation)
            # 物理意义: Q = Integral(P dt)
            f_sum = f'{col}_sum_{w}s'
            feat[f_sum] = feat[col].rolling(window=w, min_periods=1).sum()
            
            dynamics_features.append(f_sum)

        # ==========================================
        # 2.5 [补充] 时间指纹 —— 速率脱节 (Time-Rate Decoupling)
        # ==========================================
        # 属于"物理形态特征"的一部分，但依赖于步骤2生成的 slope
        
        # 收集刚刚生成的 10s slope 特征
        # [修改] 仅计算 S1 和 S7 的斜率差值，不再追求全场一致性
        if 'S1_slope_10s' in feat.columns and 'S7_slope_10s' in feat.columns:
            # 速率脱节：核心区(S1)与边缘区(S7)的升温速率差
            # 物理意义：如果S1狂升而S7不动，说明热传导受阻(鼓包)或干烧起始
            # 注意：借用 'S_Slope_Spatial_Std_10s' 变量名以保持下游兼容，实际含义为 S1 - S7 的斜率差
            feat['S_Slope_Spatial_Std_10s'] = feat['S1_slope_10s'] - feat['S7_slope_10s']
            
            # !!! 关键操作：将其归入 morph_features 组，参与后续形态学交互 !!!
            morph_features.append('S_Slope_Spatial_Std_10s') # [修改] 仅添加唯一的物理特征

        # 为了防止计算中产生NaN导致后续交互报错，填充一次0
        feat = feat.fillna(0)

        # ==========================================
        # 4. 暴力数学交互层 (Math Interactions) - 深度融合版
        # ==========================================
        # 策略：Group 1 (Morph), Group 2 (Temp), Group 3 (Power)
        # 核心：执行 1v2, 1v3, 2v3 的两两交互，以及 1v2v3 的三者交互
        
        print(">>> 构建深度交互特征池...")
        
        # --- [Step A] 动态构建三大特征组 (Anti-Ghosting) ---
        # 严格基于当前 feat.columns 存在性进行筛选
        
        # Group 1: 物理形态 (Morphology)
        group_morph = [c for c in morph_features if c in feat.columns]
        
        # Group 2: 温度体系 (Temp)
        # 包含 S1-S7, Mean, Center, Temp 以及相关的 slope, acc, std
        group_temp = []
        for col in feat.columns:
            # 排除已在 Morph 组的
            if col in group_morph: continue
            # 排除 Power/Current/Target
            if any(x in col for x in ['Power', 'Current', 'Target']): continue
            
            # 必须包含温度关键词
            if any(k in col for k in ['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'Mean', 'Center', 'Temp']):
                group_temp.append(col)
                
        # Group 3: 功率体系 (Power)
        group_power = []
        for col in feat.columns:
            # 排除 CumSum (全量累计值数值过大，不宜参与乘法交互)
            if 'CumSum' in col: continue
            
            if 'Power' in col or 'Current' in col:
                group_power.append(col)

        print(f"  |-- [Group Status] Morph: {len(group_morph)}, Temp: {len(group_temp)}, Power: {len(group_power)}")
        
        # 错误检查点
        if len(group_temp) == 0:
            print("  ! [CRITICAL WARNING] 温度特征组为空！请检查列名定义")

        new_math_feats = {}
        epsilon = 1e-6

        # --- [Step B] 两两交互 (Pairwise) ---
        # --- [Step B] 两两交互 (Pairwise) - 原子特征精确对撞 ---
        # 核心逻辑：摒弃S1-S7全家桶，仅聚焦于"4个原子特征"及其动力学衍生指标
        
        # 1. 定义原子特征池 (Atomic Pool)
        # 包含: S1(核心), S7(边缘), S_Mean(整体), Center_Temp(定位)
        atom_roots = ['S1', 'S7', 'S_Mean', 'Center_Temp']
        atom_pool = []
        for root in atom_roots:
            # 捕获: 原始值, mean, slope, acc, std
            # 过滤: 排除 'Phy_S1_Prominence' 等形态特征，只取时序衍生项
            related = [c for c in feat.columns if c == root or (c.startswith(root + '_') and 'Phy' not in c)]
            atom_pool.extend(related)
            
        # 2. 定义功率特征池 (Power Pool)
        # 同样排除 CumSum，仅保留瞬时功率和短时窗口能量(30s sum)
        power_pool = [c for c in feat.columns if ('Power' in c or 'Current' in c) and 'CumSum' not in c]

        print(f"  - 两两交互池: Atom={len(atom_pool)}, Power={len(power_pool)}")

        # 3. 执行交互
        # [逻辑1] 状态 x 能量 (State x Energy) -> 核心热力学响应
        for t in atom_pool:
            for p in power_pool:
                # 能量积 (Power * State): 高功率下的高响应
                new_math_feats[f'Inter2_Mult_{t}_x_{p}'] = feat[t] * feat[p]
                # 广义阻抗 (State / Power): 单位功率带来的状态改变 (效率指标)
                new_math_feats[f'Inter2_Ratio_{t}_div_{p}'] = feat[t] / (feat[p] + epsilon)
        
        # [逻辑2] 形态 x 能量 (Morph x Energy) -> 空间加权功率
        # 特别关注: 斑驳感(Ring_Std) 和 速率脱节(Slope_Std) 与 功率 的交互
        # 物理意义: "大功率" 驱动下的 "不均匀热响应" 是干烧的最强信号
        for m in group_morph:
            for p in power_pool:
                new_math_feats[f'Inter2_Mult_{m}_x_{p}'] = feat[m] * feat[p]
                
                # 针对这两个新指纹，增加除法交互 (归一化)
                # 例如: Power / Ring_Std -> 单位斑驳度下的功率支撑能力 (如果此值突降，说明热场崩溃)
                if 'Ring_Std' in m or 'Slope_Spatial_Std' in m:
                     new_math_feats[f'Inter2_Ratio_{p}_div_{m}'] = feat[p] / (feat[m] + epsilon)

        # [逻辑3] 状态 x 形态 (State x Morph) -> 空间-状态耦合
        # 物理场景: 当前温度状态(如S1_slope)与热分布形态(如孤峰)的直接交互
        for t in atom_pool:
            for m in group_morph:
                new_math_feats[f'Inter2_Mult_{t}_x_{m}'] = feat[t] * feat[m]

        # --- [Step C] 三三交互 (Tri-way) - 复合物理场构建 ---
        # 物理意义: 融合 形态(Morph)、功率(Power)、温度(Temp) 三维特征
        
        # 1. 筛选三三交互的核心变量
        # 规则A: S1/S7 仅保留 原始值, slope, acc (严格排除 mean/std)
        # 规则B: S_Mean/Center 仅保留 原始值
        tri_temp = []
        for c in atom_pool:
            if 'S1' in c or 'S7' in c:
                # 排除 mean 和 std，只留 原始值/slope/acc
                if any(x in c for x in ['mean', 'std']): continue
                tri_temp.append(c)
            elif 'S_Mean' in c or 'Center_Temp' in c:
                # 仅保留原始值 (S_Mean 和 Center_Temp 本身即为原始值)
                if c in ['S_Mean', 'Center_Temp']:
                    tri_temp.append(c)
                    
        tri_morph = group_morph
        tri_power = power_pool
        
        print(f"  - 三三交互池: Morph={len(tri_morph)}, Power={len(tri_power)}, Temp={len(tri_temp)}")

        # 2. 执行复杂交互
        for m in tri_morph:
            for p in tri_power:
                for t in tri_temp:
                    # [运算1] 连乘耦合 (Coupling): 形态 * 功率 * 状态
                    # 场景: 恶劣形态下，大功率对高温/高升温率的极端激化
                    new_math_feats[f'Inter3_Mult_{m}_{p}_{t}'] = feat[m] * feat[p] * feat[t]
                    
                    # [运算2] 复合效率 (Efficiency): (形态 * 功率) / 状态
                    # 场景: 产生单位状态响应(如1度温升)所需的"加权能量" -> 类似"热阻"
                    # 物理含义: 如果此值很高，说明投入了大量形态加权功率，但温升(t)很小 -> 热惰性大或加热受阻
                    # 仅当 t 为动力学指标(slope/acc)时计算此项
                    if 'slope' in t or 'acc' in t:
                        val = (feat[m] * feat[p]) / (feat[t].abs() + epsilon)
                        new_math_feats[f'Inter3_Eff_{m}_x_{p}_div_{t}'] = val

                    # [运算3] 形态修正强度 (Correction): 功率 * (形态 / 状态)
                    # 场景: 功率作为放大器，衡量形态畸变相对于当前温度状态的严重程度
                    # 物理含义: 在低温(t小)时，同样的偏心(m)带来的风险比高温时更大(分母小值大)
                    val_corr = feat[p] * (feat[m] / (feat[t].abs() + epsilon))
                    new_math_feats[f'Inter3_Corr_{p}_x_{m}_div_{t}'] = val_corr

        # --- [Step D] 合并与输出 ---
        if new_math_feats:
            new_feats_df = pd.DataFrame(new_math_feats, index=feat.index)
            # 极值清洗 (处理除零引出的inf)
            new_feats_df = new_feats_df.replace([np.inf, -np.inf], 0).fillna(0)
            feat = pd.concat([feat, new_feats_df], axis=1)

        print(f"  [Complete] 交互计算完毕. 新增特征: {len(new_math_feats)} -> 总列数: {feat.shape[1]}")
        
        # [Sanity Check] 关键变量抽样检查
        print(f"  [Sanity Check] 关键值抽样 (Mean / Max):")
        check_keys = ['S1_slope_10s', 'Power_sum_30s']
        # 尝试抽取一个新生成的交互特征
        if new_math_feats:
            sample_key = list(new_math_feats.keys())[0]
            check_keys.append(sample_key)
            
        for k in check_keys:
            if k in feat.columns:
                mean_val = feat[k].mean()
                max_val = feat[k].max()
                print(f"    |-- {k[:30]:<30}: {mean_val:.2f} / {max_val:.2f}")
            else:
                print(f"    |-- {k:<30}: [MISSING]")
        print("-" * 50)
        
        return feat

    def batch_process(self, input_dir):
        """批量处理目录下所有文件"""
        csv_files = glob.glob(os.path.join(input_dir, "*.csv"))
        print(f"\n>>> [Batch Process] 启动批量处理, 目标目录: {input_dir}")
        print(f">>> 找到 {len(csv_files)} 个 CSV 文件")
        
        all_data = []
        success_count = 0
        
        for i, f in enumerate(csv_files):
            print(f"\n[Processing File {i+1}/{len(csv_files)}] {os.path.basename(f)}")
            df_pre = self.load_and_preprocess(f)
            
            if df_pre is not None:
                df_feat = self.generate_features(df_pre)
                if df_feat is not None:
                    all_data.append(df_feat)
                    success_count += 1
            else:
                print(f"  ! [SKIP] 预处理返回空，跳过该文件")
                
        print(f"\n>>> [Batch Summary] 处理完成. 成功: {success_count}, 总计: {len(csv_files)}")
        
        if not all_data: return None
        return pd.concat(all_data, ignore_index=True)

    def select_features(self, full_df, top_n=15):
        """特征筛选 (RF + 物理互补 + 强制多样性)"""
        print(f"\n>>> [Feature Selection] 开始特征筛选 (RF + 物理互补 + 多样性增强)")
        
        # [修改] 排除非数值列 (如 Sample_ID)
        exclude_cols = ['Target_Panel', 'Target_Bottom', 'Sample_ID']
        feature_cols = [c for c in full_df.columns if c not in exclude_cols]
        
        # 仅选择数值类型列进行训练，防止字符串列报错
        X_df = full_df[feature_cols].select_dtypes(include=[np.number])
        feature_cols = X_df.columns.tolist() # 更新为纯数值列
        
        X = X_df.replace([np.inf, -np.inf], 0).fillna(0)
        y = full_df['Target_Panel']
        
        print(f"  |-- 输入矩阵形状: {X.shape}")
        
        # 1. 随机森林重要性排序
        print("  |-- 正在训练 RandomForestRegressor 进行重要性排序...")
        rf = RandomForestRegressor(n_estimators=30, max_depth=10, n_jobs=-1, random_state=42)
        rf.fit(X, y)
        
        rank_data = pd.DataFrame({
            'Feature': feature_cols,
            'Importance': rf.feature_importances_
        }).sort_values(by='Importance', ascending=False)
        
        print(f"  |-- RF筛选完成. Top 3 特征: {rank_data['Feature'].head(3).tolist()}")
        
        # 2. 锁定核心 Top 10 (基础性能保证) + 强制白名单
        sorted_features = rank_data['Feature'].tolist()
        
        # [新增] 强制白名单 (Whitelist): 无论排名如何，必须保留的物理底线
        # 1. CumSum: 累计能量 (防干烧的时间尺度标尺)
        whitelist_patterns = ['Power_CumSum'] 
        whitelist_features = [f for f in feature_cols if any(p in f for p in whitelist_patterns)]
        
        # 初始化选择列表 (去重)
        selected_features = list(set(whitelist_features))
        print(f"  |-- [Whitelist] 强制保留物理底线: {selected_features}")
        
        # 补充 Top N 高分特征 (填满至少10个)
        for f in sorted_features:
            if len(selected_features) >= 10: break
            if f not in selected_features:
                selected_features.append(f)
                
        print(f"  |-- 已锁定核心 Top 10 + 白名单特征 (当前数量: {len(selected_features)})")
        
        # 3. 定义物理类别识别函数
        def get_phy_category(name):
            if 'Phy_' in name: return 'Morph'       # 形态学 (Morphology)
            if 'slope' in name: return 'Trend'      # 趋势项 (Trend)
            if 'std' in name: return 'Stability'    # 稳定性 (Stability)
            if 'Power' in name or 'Current' in name: return 'Energy' # 能量项 (Energy)
            return 'Static'                         # 静态温度 (Static)
            
        # 统计当前已选特征的类别分布
        current_cats = [get_phy_category(f) for f in selected_features]
        cat_counts = pd.Series(current_cats).value_counts().to_dict()
        print(f"  |-- 当前类别分布: {cat_counts}")

        # 4. 增强版挽回机制
        print("  |-- 启动增强版互补机制 (优先挽回缺失的物理类别)...")
        candidate_features = sorted_features[10:]
        corr_matrix = X.corr().abs()
        
        # 目标：总数不超过 25 个，且尽可能覆盖不同类别
        max_features = top_n + 10
        
        for candidate in candidate_features:
            if len(selected_features) >= max_features: break
            
            # 计算最大相关性
            max_corr = corr_matrix.loc[candidate, selected_features].max()
            
            # 判别该特征的类别
            cand_cat = get_phy_category(candidate)
            
            # 动态阈值策略：
            # 实时计算当前类别的数量
            current_cat_count = sum(1 for f in selected_features if get_phy_category(f) == cand_cat)
            
            threshold = 0.70 # 默认阈值
            if current_cat_count == 0:
                threshold = 0.90 # 极其稀缺，大幅放宽门槛，优先通过
            elif current_cat_count > 3:
                threshold = 0.40 # 已经太多，严格限制
            
            if max_corr < threshold:
                selected_features.append(candidate)
                reason = "稀缺" if current_cat_count == 0 else "互补"
                print(f"    [Rescue] 挽回特征 ({cand_cat:<8}): {candidate[:30]:<30} (Corr: {max_corr:.2f}, Reason: {reason})")
                logger.info(f"挽回特征 [{cand_cat}]: {candidate} (Corr: {max_corr:.2f}, Reason: {reason})")
        
        self.selected_features = selected_features
        print(f"  [Complete] 最终选定 {len(self.selected_features)} 个特征")
        logger.info(f"最终选定 {len(self.selected_features)} 个特征: {self.selected_features}")
        
        # 保存重要性图
        plt.figure(figsize=(10, 8))
        sns.barplot(x='Importance', y='Feature', data=rank_data.head(20))
        plt.title('Top 20 Feature Importance')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'feature_importance.png'))
        plt.close()
        
        return self.selected_features

    def visualize_verification(self, file_path):
        """可视化验证报告"""
        if not self.selected_features: return
        try:
            df_pre = self.load_and_preprocess(file_path)
            if df_pre is None: return
            df_feat = self.generate_features(df_pre)
            
            # 准备数据
            target_cols = [c for c in ['Target_Panel', 'Target_Bottom'] if c in df_feat.columns]
            plot_cols = self.selected_features + target_cols
            
            # 标准化用于对比趋势
            scaler = StandardScaler()
            df_scaled = pd.DataFrame(scaler.fit_transform(df_feat[plot_cols]), 
                                   columns=plot_cols, index=df_feat.index)
            
            # 创建图表
            fig = make_subplots(rows=2, cols=1, 
                              subplot_titles=["特征与目标趋势对比 (标准化)", "原始温度数据"],
                              vertical_spacing=0.1)
            
            # Row 1: 所有特征趋势
            for col in plot_cols:
                line_width = 3 if col in target_cols else 1
                opacity = 1.0 if col in target_cols else 0.7
                fig.add_trace(go.Scatter(x=df_feat.index, y=df_scaled[col], name=f"{col}(Std)",
                                       line=dict(width=line_width), opacity=opacity), row=1, col=1)
                
            # Row 2: 原始温度
            if 'Target_Panel' in df_feat.columns:
                fig.add_trace(go.Scatter(x=df_feat.index, y=df_feat['Target_Panel'], 
                                       name="面板温度(原始)", line=dict(color='red', width=2)), row=2, col=1)
            if 'Target_Bottom' in df_feat.columns:
                fig.add_trace(go.Scatter(x=df_feat.index, y=df_feat['Target_Bottom'], 
                                       name="锅底温度(原始)", line=dict(color='black', dash='dot')), row=2, col=1)
                
            fig.update_layout(height=800, title_text=f"分析报告: {os.path.basename(file_path)}")
            output_html = os.path.join(self.output_dir, f"Viz_{os.path.basename(file_path)}.html")
            fig.write_html(output_html)
            
        except Exception as e:
            logger.error(f"可视化失败: {e}")

    def export_training_data(self, full_df):
        """导出训练数据"""
        # [修改] 在输出列中包含 Sample_ID，并将其放在第一列方便查看
        cols = ['Sample_ID'] + self.selected_features + ['Target_Panel']
        
        # 确保 Sample_ID 存在 (防止某些异常情况)
        if 'Sample_ID' not in full_df.columns:
            logger.warning("Sample_ID 列缺失，无法导出样本标识")
            cols = [c for c in cols if c != 'Sample_ID']

        out_path = os.path.join(self.output_dir, "lstm_training_data.csv")
        full_df[cols].to_csv(out_path, index=False)
        logger.info(f"训练数据已保存: {out_path}")
        
        with open(os.path.join(self.output_dir, 'selected_features.txt'), 'w') as f:
            f.write('\n'.join(self.selected_features))

if __name__ == "__main__":
    # 配置路径
    INPUT_DIR = r"F:\温度模型\1.9huibao数据-副本"
    OUTPUT_DIR = r"F:\温度模型\1.9huibao数据-副本\14特征工程"
    
    print(">>> 启动物理机理增强版特征工程...")
    engineer = LSTMFeatureEngineer(OUTPUT_DIR)
    
    full_dataset = engineer.batch_process(INPUT_DIR)
    
    if full_dataset is not None:
        engineer.select_features(full_dataset, top_n=15)
        engineer.export_training_data(full_dataset)
        
        # 抽取前3个文件做可视化验证
        csv_files = glob.glob(os.path.join(INPUT_DIR, "*.csv"))
        for f in csv_files[:3]:
            engineer.visualize_verification(f)
            
        print(">>> 处理完成！")
    else:
        print(">>> 错误：未生成有效数据")
