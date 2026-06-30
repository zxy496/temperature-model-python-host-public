# -*- coding: utf-8 -*-
import random
from pathlib import Path
from typing import List, Optional, Tuple

import chardet
import pandas as pd


# ===================== 用户配置区 =====================
INPUT_DIR = Path(r"F:\温度模型\面板温度实验数据汇总\长样本")
OUTPUT_DIR = Path(r"F:\温度模型\面板温度实验数据汇总\长样本\短样本")
MIN_ROWS_PER_SLICE = 1500
MAX_ROWS_PER_SLICE = 2000
RANDOM_SEED = 42  # 如不想固定结果，可改为 None
# =====================================================


def detect_file_encoding(file_path: Path, sample_size: int = 20000) -> Tuple[Optional[str], float]:
    """检测文件编码。"""
    try:
        with open(file_path, "rb") as f:
            raw_data = f.read(sample_size)
            result = chardet.detect(raw_data)
            return result.get("encoding"), result.get("confidence", 0.0)
    except Exception as e:
        print(f"编码检测失败: {file_path} | {e}")
        return None, 0.0



def read_csv_with_encoding(file_path: Path) -> pd.DataFrame:
    """自动检测并尝试多种编码读取 CSV 文件。"""
    detected_encoding, confidence = detect_file_encoding(file_path)
    print(f"  编码检测结果: {detected_encoding} (置信度: {confidence:.2f})")

    encodings_to_try = ["utf-8", "utf-8-sig", "gbk", "gb18030", "gb2312", "latin1"]

    if detected_encoding and confidence > 0.7:
        detected_lower = detected_encoding.lower()
        if detected_lower in encodings_to_try:
            encodings_to_try.remove(detected_lower)
        encodings_to_try.insert(0, detected_lower)

    last_error: Optional[Exception] = None
    for encoding in encodings_to_try:
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            print(f"  成功使用编码 '{encoding}' 读取文件")
            return df
        except (UnicodeDecodeError, UnicodeError) as e:
            last_error = e
            continue
        except Exception as e:
            last_error = e
            print(f"  使用编码 '{encoding}' 读取失败: {e}")
            continue

    raise RuntimeError(f"所有编码尝试失败: {file_path} | 最后错误: {last_error}")



def find_ad_csv_files(input_dir: Path) -> List[Path]:
    """查找目录下所有以 _AD.csv 结尾的文件。"""
    return sorted(input_dir.rglob("*_TEMP.csv"))



def split_dataframe_randomly(df: pd.DataFrame, min_rows: int, max_rows: int) -> List[pd.DataFrame]:
    """
    按顺序随机切割 DataFrame。

    规则：
    1. 只要剩余行数 >= min_rows，就随机切一段；
    2. 每段长度在 [min_rows, min(max_rows, 剩余行数)] 之间；
    3. 最后如果剩余行数 < min_rows，也单独保留为最后一段；
    4. 不打乱原始顺序。
    """
    total_rows = len(df)
    start = 0
    parts: List[pd.DataFrame] = []

    while total_rows - start >= min_rows:
        remaining = total_rows - start
        current_max = min(max_rows, remaining)
        slice_size = random.randint(min_rows, current_max)

        end = start + slice_size
        parts.append(df.iloc[start:end].copy())
        start = end

    if start < total_rows:
        parts.append(df.iloc[start:].copy())

    return parts



def save_splits(original_file: Path, splits: List[pd.DataFrame], input_dir: Path, output_dir: Path) -> None:
    """保存切割结果，并在原文件名后追加 _切割1、_切割2 ..."""
    relative_parent = original_file.parent.relative_to(input_dir)
    target_dir = output_dir / relative_parent
    target_dir.mkdir(parents=True, exist_ok=True)

    original_stem = original_file.stem

    for index, part_df in enumerate(splits, start=1):
        output_name = f"{original_stem}_切割{index}.csv"
        output_path = target_dir / output_name
        part_df.to_csv(output_path, index=False, header=True, encoding="utf-8-sig")
        print(f"  保存: {output_path} | 行数: {len(part_df)}")



def main() -> None:
    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)

    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"输入目录不存在: {INPUT_DIR}")

    if MIN_ROWS_PER_SLICE <= 0 or MAX_ROWS_PER_SLICE <= 0:
        raise ValueError("切割行数必须大于 0")
    if MIN_ROWS_PER_SLICE > MAX_ROWS_PER_SLICE:
        raise ValueError("最小切割行数不能大于最大切割行数")

    ad_files = find_ad_csv_files(INPUT_DIR)
    if not ad_files:
        print(f"未找到任何 _AD.csv 文件: {INPUT_DIR}")
        return

    print("=" * 60)
    print(f"输入目录: {INPUT_DIR}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"找到 _AD.csv 文件数量: {len(ad_files)}")
    print(f"随机切割范围: {MIN_ROWS_PER_SLICE}-{MAX_ROWS_PER_SLICE} 行")
    print("=" * 60)

    total_output_files = 0
    for file_path in ad_files:
        print(f"\n处理文件: {file_path}")
        df = read_csv_with_encoding(file_path)
        splits = split_dataframe_randomly(df, MIN_ROWS_PER_SLICE, MAX_ROWS_PER_SLICE)
        save_splits(file_path, splits, INPUT_DIR, OUTPUT_DIR)
        total_output_files += len(splits)
        print(f"  共切割为 {len(splits)} 份")

    print("\n" + "=" * 60)
    print(f"处理完成，共输出 {total_output_files} 个切割文件")
    print("说明：最后不足 200 行的剩余部分也已单独保留")
    print("=" * 60)


if __name__ == "__main__":
    main()