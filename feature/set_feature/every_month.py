import os
import re
import argparse
from datetime import datetime
from tqdm import tqdm
from collections import defaultdict

def generate_target_months(start_year, start_month, end_year, end_month):

    months = []
    current_year, current_month = start_year, start_month
    while (current_year < end_year) or (current_year == end_year and current_month <= end_month):
        month_str = f"{current_year}-{current_month:02d}"
        months.append(month_str)

        current_month += 1
        if current_month > 12:
            current_month = 1
            current_year += 1

    return months

def extract_relay_from_consensus(file_path):


    relay_pattern = re.compile("""
        ^r\s+               # 中继行起始标识（r后加空格）
        \S+\s+              # 中继名称（无需提取，忽略）
        \S+\s+              # 指纹字段1（忽略）
        \S+\s+              # 指纹字段2（忽略）
        \S+\s+              # 发布时间（忽略）
        \S+\s+              # 发布时间（忽略）
        (\d+\.\d+\.\d+\.\d+)\s+# 捕获中继IP（如104.53.221.159）
        (\d+)\s+            # 捕获中继端口（如9001）
        .*$                 # 后续字段（如0，忽略）
    """, re.VERBOSE | re.MULTILINE)

    relays_in_file = set()
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            file_content = f.read()

        matches = relay_pattern.findall(file_content)
        for ip, port in matches:
            relay_key = f"{ip}:{port}"
            relays_in_file.add(relay_key)

    except Exception as e:
        print(f"⚠️  处理文件 {os.path.basename(file_path)} 时出错：{str(e)}")

    return relays_in_file

def process_single_month(consensus_root_dir, month_str, output_dir):


    output_file = os.path.join(output_dir, f"monthly_unique_relays_{month_str}.txt")
    if os.path.exists(output_file):

        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                relay_count = sum(1 for line in f if line.strip())
            print(f"✅ 月份 {month_str} 数据已存在：{relay_count} 个中继，跳过处理")
            return relay_count
        except Exception as e:
            print(f"⚠️  读取已存在的文件 {os.path.basename(output_file)} 时出错：{str(e)}")

    month_consensus_dir = os.path.join(consensus_root_dir, f"consensuses-{month_str}")
    if not os.path.exists(month_consensus_dir):
        print(f"❌ 月份 {month_str} 的共识文件夹不存在：{month_consensus_dir}")
        return 0

    all_consensus_files = []
    for date_dir in os.listdir(month_consensus_dir):
        date_dir_path = os.path.join(month_consensus_dir, date_dir)
        if not os.path.isdir(date_dir_path):
            continue

        for file_name in os.listdir(date_dir_path):
            if file_name.endswith("-consensus"):
                all_consensus_files.append(os.path.join(date_dir_path, file_name))

    if not all_consensus_files:
        print(f"❌ 月份 {month_str} 无共识文件")
        return 0

    monthly_unique_relays = set()
    pbar = tqdm(
        total=len(all_consensus_files),
        desc=f"🔍 处理 {month_str}",
        unit="文件",
        leave=True
    )

    for file_path in all_consensus_files:
        file_relays = extract_relay_from_consensus(file_path)
        monthly_unique_relays.update(file_relays)
        pbar.update(1)
    pbar.close()

    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            for relay in sorted(monthly_unique_relays):
                f.write(f"{relay}\n")
        print(f"✅ 月份 {month_str} 处理完成：{len(monthly_unique_relays)} 个唯一中继，已保存至 {os.path.basename(output_file)}\n")
    except Exception as e:
        print(f"❌ 保存月份 {month_str} 结果时出错：{str(e)}\n")
        return 0

    return len(monthly_unique_relays)

def main():
    parser = argparse.ArgumentParser(description="按月提取Tor网络中继信息")
    parser.add_argument("--start_year", type=int, required=True, help="起始年份，例如：2022")
    parser.add_argument("--start_month", type=int, required=True, help="起始月份，例如：12")
    parser.add_argument("--end_year", type=int, required=True, help="结束年份，例如：2024")
    parser.add_argument("--end_month", type=int, required=True, help="结束月份，例如：11")
    parser.add_argument("--consensus_root_dir", type=str, required=True,
                        help="共识文件根目录路径")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="结果输出目录路径")

    args = parser.parse_args()


    if not (1 <= args.start_month <= 12):
        print("错误: 起始月份必须在1-12之间")
        return

    if not (1 <= args.end_month <= 12):
        print("错误: 结束月份必须在1-12之间")
        return

    if (args.start_year > args.end_year) or \
       (args.start_year == args.end_year and args.start_month > args.end_month):
        print("错误: 起始时间不能晚于结束时间")
        return


    os.makedirs(args.output_dir, exist_ok=True)
    target_months = generate_target_months(args.start_year, args.start_month, args.end_year, args.end_month)
    print(f"📅 目标处理月份：{target_months[0]} 至 {target_months[-1]}（共{len(target_months)}个月）")
    print(f"📁 共识文件根目录：{args.consensus_root_dir}")
    print(f"📁 结果输出目录：{args.output_dir}\n")


    monthly_stats = defaultdict(int)
    failed_months = []
    skipped_months = []

    for month in target_months:
        relay_count = process_single_month(args.consensus_root_dir, month, args.output_dir)
        if relay_count > 0:
            monthly_stats[month] = relay_count
        elif relay_count == 0 and os.path.exists(os.path.join(args.output_dir, f"monthly_unique_relays_{month}.txt")):

            skipped_months.append(month)
        else:
            failed_months.append(month)


    print("=" * 80)
    print("                        按月唯一中继统计汇总")
    print("=" * 80)
    print(f"{'月份':<12} {'唯一中继数量':<18} {'状态'}")
    print("-" * 80)

    total_relays = 0
    for month in target_months:
        count = monthly_stats.get(month, 0)
        if count > 0:
            status = "✅ 成功"
        elif os.path.exists(os.path.join(args.output_dir, f"monthly_unique_relays_{month}.txt")):
            status = "🔁 已存在"
        else:
            status = "❌ 失败"
        print(f"{month:<12} {count:<18,} {status}")
        total_relays += count

    print("-" * 80)
    print(f"{'总计（所有月份中继总数）':<12} {total_relays:<18,}")
    print(f"{'处理成功的月份数':<12} {len(monthly_stats) - len(skipped_months):<18}")
    print(f"{'已存在的月份数':<12} {len(skipped_months):<18}")
    print(f"{'处理失败的月份数':<12} {len(failed_months):<18}")
    if failed_months:
        print(f"{'失败的月份':<12} {', '.join(failed_months)}")
    print("=" * 80)
    print("🎉 所有月份处理完毕！")

if __name__ == "__main__":
    main()
