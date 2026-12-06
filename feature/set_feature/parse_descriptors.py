import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


"""
从Tor描述符文件中提取中继信息
支持处理单个月份的数据
"""

import os
import sys
import json
import argparse
from datetime import datetime
from collections import defaultdict
import multiprocessing as mp
from functools import partial
import time
import re

def collect_descriptor_files(descriptor_dir):

    file_paths = []


    hex_dirs = [f"{i:x}" for i in range(16)]

    for first_dir in hex_dirs:
        first_dir_path = os.path.join(descriptor_dir, first_dir)
        if not os.path.isdir(first_dir_path):
            continue

        for second_dir in hex_dirs:
            second_dir_path = os.path.join(first_dir_path, second_dir)
            if not os.path.isdir(second_dir_path):
                continue


            for filename in os.listdir(second_dir_path):
                file_path = os.path.join(second_dir_path, filename)
                if os.path.isfile(file_path):
                    file_paths.append(file_path)

    return file_paths

def create_initial_relays_from_consensus(consensus_file_path):

    relays = []

    if not os.path.exists(consensus_file_path):
        print(f"❌ 共识文件不存在: {consensus_file_path}")
        return relays

    try:
        with open(consensus_file_path, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]

        for line in lines:

            parts = line.split('_')
            if len(parts) == 2:
                ip, port = parts[0], parts[1]
                if port.isdigit():
                    relays.append({
                        "ip": ip,
                        "port": port
                    })
    except Exception as e:
        print(f"❌ 解析共识文件出错：{str(e)}")
        return []

    return relays

def load_existing_descriptor_data(existing_descriptor_path):

    existing_relays = {}
    if os.path.exists(existing_descriptor_path):
        try:
            with open(existing_descriptor_path, 'r', encoding='utf-8') as f:
                loaded_relays = json.load(f)


            for relay in loaded_relays:
                if 'ip' in relay and 'port' in relay:
                    key = f"{relay['ip']}:{relay['port']}"
                    existing_relays[key] = relay

            print(f"📥 成功加载现有描述符数据文件，共包含 {len(existing_relays)} 个中继")
        except Exception as e:
            print(f"⚠️ 加载现有描述符数据文件失败: {str(e)}")
    else:
        print(f"⚠️ 现有描述符数据文件不存在: {existing_descriptor_path}")
    return existing_relays

def parse_descriptor_file(file_path, target_relays, found_relays):

    result = {}
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()


        router_pattern = r'^router\s+(\S+)\s+(\d+\.\d+\.\d+\.\d+)\s+(\d+)'
        router_match = re.search(router_pattern, content, re.MULTILINE)

        if not router_match:
            return result


        ip = router_match.group(2)
        port = router_match.group(3)
        relay_key = f"{ip}:{port}"


        if relay_key not in target_relays or relay_key in found_relays:
            return result

        nickname = router_match.group(1)


        platform_pattern = r'^platform\s+Tor\s+([\d.]+)\s+on\s+(.+)$'
        platform_match = re.search(platform_pattern, content, re.MULTILINE)
        tor_version = platform_match.group(1) if platform_match else ""
        platform = platform_match.group(2) if platform_match else ""


        contact_pattern = r'^contact\s+(.+)$'
        contact_match = re.search(contact_pattern, content, re.MULTILINE)
        contactinfo = contact_match.group(1) if contact_match else ""


        if nickname or tor_version or platform or contactinfo:

            result[relay_key] = {
                "nickname": nickname,
                "tor_version": tor_version,
                "platform": platform,
                "contactinfo": contactinfo
            }

    except Exception as e:


        pass

    return result

def process_descriptor_files(target_relays, found_relays, base_path, year_month):

    monthly_updates = {}


    remaining_relays = len(target_relays) - len(found_relays)
    if remaining_relays <= 0:
        print("✅ 所有中继信息已完整，无需处理描述符文件")
        return monthly_updates


    year, month = map(int, year_month.split('-'))


    if month == 1:
        prev_year = year - 1
        prev_month = 12
    else:
        prev_year = year
        prev_month = month - 1

    prev_year_month = f"{prev_year}-{prev_month:02d}"

    print(f"🔍 将处理 {year_month} 和 {prev_year_month} 两个月份的描述符文件")


    file_paths = []


    current_descriptor_dir = os.path.join(base_path, f"server-descriptors-{year_month}")
    if os.path.exists(current_descriptor_dir):
        current_files = collect_descriptor_files(current_descriptor_dir)
        file_paths.extend(current_files)
        print(f"📁 {year_month} 共找到 {len(current_files)} 个描述符文件")
    else:
        print(f"ℹ️ 目录 {current_descriptor_dir} 不存在，跳过该月份")


    prev_descriptor_dir = os.path.join(base_path, f"server-descriptors-{prev_year_month}")
    if os.path.exists(prev_descriptor_dir):
        prev_files = collect_descriptor_files(prev_descriptor_dir)
        file_paths.extend(prev_files)
        print(f"📁 {prev_year_month} 共找到 {len(prev_files)} 个描述符文件")
    else:
        print(f"ℹ️ 目录 {prev_descriptor_dir} 不存在，跳过该月份")

    if not file_paths:
        print("ℹ️ 没有找到任何描述符文件，跳过处理")
        return monthly_updates

    print(f"📁 总共找到 {len(file_paths)} 个描述符文件待处理")


    num_cpus = mp.cpu_count()
    if len(file_paths) > 0 and num_cpus > 1:

        process_num = min(num_cpus - 1, 16, max(4, remaining_relays // 100))
        print(f"🚀 使用 {process_num} 个进程并行处理...")

        with mp.Pool(processes=process_num) as pool:

            partial_parse = partial(parse_descriptor_file, target_relays=target_relays, found_relays=found_relays)


            processed_count = 0
            last_progress = 0
            for file_updates in pool.imap_unordered(partial_parse, file_paths, chunksize=50):
                monthly_updates.update(file_updates)
                processed_count += 1


                progress = processed_count / len(file_paths) * 100
                if (int(progress) > last_progress and int(progress) % 1 == 0) or \
                   processed_count % 10000 == 0 or \
                   processed_count == len(file_paths):
                    print(f"\r进度: {progress:.1f}% ({processed_count}/{len(file_paths)})", end='', flush=True)
                    last_progress = int(progress)


                if len(found_relays) + len(monthly_updates) >= len(target_relays):
                    print(f"\n✅ 所有中继信息已找到，提前结束处理")

                    pool.terminate()
                    break

            print()
    else:

        print("🐢 使用单进程处理...")
        last_progress = 0
        for i, file_path in enumerate(file_paths):
            file_updates = parse_descriptor_file(file_path, target_relays, found_relays)
            monthly_updates.update(file_updates)


            progress = (i + 1) / len(file_paths) * 100
            if (int(progress) > last_progress and int(progress) % 1 == 0) or \
               (i + 1) % 10000 == 0 or \
               i + 1 == len(file_paths):
                print(f"\r进度: {progress:.1f}% ({i+1}/{len(file_paths)})", end='', flush=True)
                last_progress = int(progress)


            if len(found_relays) + len(monthly_updates) >= len(target_relays):
                print(f"\n✅ 所有中继信息已找到，提前结束处理")
                break
        print()

    print(f"✅ 处理完成 {year_month}：从描述符文件中找到了 {len(monthly_updates)} 个中继的信息")
    return monthly_updates

def process_month(year, month, descriptor_base, output_dir, existing_descriptor_path):


    year_month = f"{year}-{month:02d}"
    print(f"\n==================== 🚀 开始处理 {year_month} ====================")


    consensus_file = os.path.join(
        os.path.dirname(output_dir), "consensus_data", f"{year}_{month:02d}_relays.txt"
    )

    json_output_path = os.path.join(output_dir, f"{year}_{month:02d}.json")

    print(f"📂 共识文件路径: {consensus_file}")
    print(f"📂 输出文件路径: {json_output_path}")


    initial_relays_list = create_initial_relays_from_consensus(consensus_file)
    if not initial_relays_list:
        print(f"⚠️ 警告: 未能从共识文件 {consensus_file} 中提取到任何有效中继，跳过本月描述符处理。")
        return 0, 0

    print(f"📋 从共识文件中加载了 {len(initial_relays_list)} 个中继")


    target_relays = {}
    for relay in initial_relays_list:
        relay_key = f"{relay['ip']}:{relay['port']}"
        target_relays[relay_key] = relay


    existing_relays_dict = load_existing_descriptor_data(existing_descriptor_path)


    result_relays = {}
    found_from_existing = 0
    found_from_descriptors = 0


    found_relays = set()


    for relay_key, relay in target_relays.items():
        if relay_key in existing_relays_dict:

            result_relays[relay_key] = existing_relays_dict[relay_key]
            found_from_existing += 1
            found_relays.add(relay_key)
        else:

            result_relays[relay_key] = {
                "ip": relay["ip"],
                "port": relay["port"],
                "nickname": "",
                "tor_version": "",
                "platform": "",
                "contactinfo": ""
            }

    print(f"📊 已从现有信息文件中找到 {found_from_existing} 个中继")
    print(f"🔍 需要从描述符文件中查找 {len(target_relays) - found_from_existing} 个中继")


    if len(found_relays) < len(target_relays):
        descriptor_updates = process_descriptor_files(target_relays, found_relays, descriptor_base, year_month)


        for relay_key, info in descriptor_updates.items():
            if relay_key in result_relays:
                result_relays[relay_key].update(info)
                found_from_descriptors += 1

    total_found = found_from_existing + found_from_descriptors
    total_relays = len(target_relays)

    print(f"📊 从描述符文件中找到 {found_from_descriptors} 个中继")
    print(f"📊 总共找到信息的中继: {total_found}/{total_relays}")


    try:

        output_dir = os.path.dirname(json_output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)


        output_data = list(result_relays.values())
        with open(json_output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        print(f"📤 结果已保存至: {json_output_path}")
    except Exception as e:
        print(f"❌ 保存结果失败：{str(e)}")


    try:

        all_relays = list(existing_relays_dict.values())


        for relay_key, relay in result_relays.items():
            if relay_key not in existing_relays_dict:
                all_relays.append(relay)


        with open(existing_descriptor_path, 'w', encoding='utf-8') as f:
            json.dump(all_relays, f, indent=2, ensure_ascii=False)

        print(f"💾 现有信息文件已更新: {existing_descriptor_path}")
    except Exception as e:
        print(f"❌ 更新现有信息文件失败：{str(e)}")

    return total_relays, total_found

def main():
    parser = argparse.ArgumentParser(description='从Tor描述符文件中提取中继信息（处理单个月份）')
    parser.add_argument('--year', type=int, required=True, help='年份，例如：2025')
    parser.add_argument('--month', type=int, required=True, help='月份（1-12），例如：7')
    parser.add_argument('--descriptor_base', type=str,
                        default="",
                        help='描述符文件根目录')
    parser.add_argument('--output_dir', type=str,
                        default="",
                        help='输出文件目录')
    parser.add_argument('--existing_descriptor_path', type=str,
                        default="",
                        help='已有描述符数据文件路径')

    args = parser.parse_args()


    if not (1 <= args.month <= 12):
        print("❌ 错误：月份必须在1-12之间")
        sys.exit(1)


    print(f"📅 处理月份：{args.year}-{args.month:02d}")
    print(f"📂 输出目录：{args.output_dir}")
    print(f"📂 已有描述符数据文件：{args.existing_descriptor_path}")


    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir, exist_ok=True)


    total_month, found_month = process_month(
        args.year,
        args.month,
        args.descriptor_base,
        args.output_dir,
        args.existing_descriptor_path
    )

    print("\n==================== 🎉 处理完成 ====================")
    print(f"处理月份：{args.year}-{args.month:02d}")
    print(f"中继总数：{total_month}")
    print(f"成功找到描述符信息的中继数：{found_month}")

if __name__ == "__main__":
    main()
