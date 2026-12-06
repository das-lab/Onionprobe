import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


"""
Single command to run all time feature extraction scripts (SOSC - Single Command for Time Feature Extraction)
用于一键运行所有时间特征提取相关脚本
"""

import os
import sys
import argparse
import subprocess
from datetime import datetime

def run_command(command, description):

    print(f"\n{'='*50}")
    print(f"正在执行: {description}")
    print(f"命令: {' '.join(command)}")
    print(f"{'='*50}")

    try:
        result = subprocess.run(command, check=True, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ 执行失败: {description}")
        print(f"错误信息: {e}")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
        return False

def main():
    parser = argparse.ArgumentParser(description='一键运行所有时间特征提取脚本')
    parser.add_argument('--year', type=int, required=True, help='年份，例如：2025')
    parser.add_argument('--month', type=int, required=True, help='月份（1-12），例如：1')
    parser.add_argument('--base-dir', type=str, default="",
                        help='数据集基础目录路径')
    parser.add_argument('--output-base-dir', type=str,
                        default="",
                        help='输出文件基础目录路径')

    args = parser.parse_args()


    if not (1 <= args.month <= 12):
        print("❌ 错误：月份必须在1-12之间")
        sys.exit(1)


    year_month = f"{args.year}-{args.month:02d}"
    year = args.year
    month = args.month


    occurrence_file = ""


    time_sequence_dir = os.path.join(args.output_base_dir, "time_sequence")
    group_distances_dir = os.path.join(args.output_base_dir, "group_distances")
    feature_dir = os.path.join(args.output_base_dir, "feature")


    os.makedirs(time_sequence_dir, exist_ok=True)
    os.makedirs(group_distances_dir, exist_ok=True)
    os.makedirs(feature_dir, exist_ok=True)


    time_seq_file = os.path.join(time_sequence_dir, f"relays_time_sequences_{year_month}.txt")


    group_info_file = os.path.join(group_distances_dir, f"group_info_{year_month}.json")
    distance_file = os.path.join(group_distances_dir, f"group_distance_{year_month}.csv")


    feature_file = os.path.join(feature_dir, f"time_feature_{year_month}.json")

    print(f"📅 开始处理 {year_month} 的时间特征提取")
    print(f"📂 数据集基础目录: {args.base_dir}")
    print(f"📂 输出基础目录: {args.output_base_dir}")


    time_attract_cmd = [
        "python", "time_attract.py",
        "--occurrence-file", occurrence_file,
        "--output-file", time_seq_file,
        "--base-dir", args.base_dir
    ]

    if not run_command(time_attract_cmd, "生成时间序列"):
        print("❌ 时间序列生成失败，终止执行")
        sys.exit(1)


    distance_cmd = [
        "python", "distance.py",
        "--input_file", time_seq_file,
        "--group_info_file", group_info_file,
        "--distance_file", distance_file
    ]

    if not run_command(distance_cmd, "计算分组和距离"):
        print("❌ 分组和距离计算失败，终止执行")
        sys.exit(1)


    feature_cmd = [
        "python", "feature_attract.py",
        "--input_time_seq_file", time_seq_file,
        "--group_info_file", group_info_file,
        "--distance_file", distance_file,
        "--output_feature_file", feature_file
    ]

    if not run_command(feature_cmd, "提取时间特征"):
        print("❌ 时间特征提取失败，终止执行")
        sys.exit(1)

    print(f"\n🎉 所有任务已完成！")
    print(f"📄 时间序列文件: {time_seq_file}")
    print(f"📄 分组信息文件: {group_info_file}")
    print(f"📄 距离文件: {distance_file}")
    print(f"📄 特征文件: {feature_file}")

if __name__ == "__main__":

    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    main()
