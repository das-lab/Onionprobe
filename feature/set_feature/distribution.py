import os
import json
import time
import argparse
from multiprocessing import Pool, cpu_count
from collections import defaultdict
from functools import partial

def load_relay_details(detail_files):

    relay_details = {}

    for file_path in detail_files:
        try:

            with open(file_path, 'r', encoding='utf-8-sig') as f:
                data = json.load(f)


            if not isinstance(data, list):
                print(f"⚠️ 警告：{os.path.basename(file_path)} 不是JSON数组，已跳过")
                continue

            valid_count = 0
            for relay in data:

                if isinstance(relay, dict) and 'ip' in relay and 'port' in relay:
                    relay_key = f"{relay['ip']}:{relay['port']}"

                    relay_details[relay_key] = {
                        'location': relay.get('location', '未知'),
                        'org': relay.get('org', '未知'),
                        'tor_version': relay.get('tor_version', '未知'),
                        'platform': relay.get('platform', '未知'),
                        'port': relay['port']
                    }
                    valid_count += 1

            print(f"✅ 成功加载 {os.path.basename(file_path)}：总记录{len(data)}条，有效中继{valid_count}条")

        except FileNotFoundError:
            print(f"❌ 错误：{os.path.basename(file_path)} 文件不存在，已跳过")
        except json.JSONDecodeError as e:
            print(f"❌ 错误：解析 {os.path.basename(file_path)} 失败（JSON格式错误）：{str(e)}")
        except Exception as e:
            print(f"❌ 错误：处理 {os.path.basename(file_path)} 时异常：{str(e)}")

    total_valid = len(relay_details)
    print(f"\n📊 总计加载有效中继详细信息：{total_valid} 条\n")
    return relay_details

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

def get_monthly_files(base_dir, start_year, start_month, end_year, end_month):

    monthly_files = []

    target_months = generate_target_months(start_year, start_month, end_year, end_month)


    for month in target_months:
        filename = f"monthly_unique_relays_{month}.txt"
        full_path = os.path.join(base_dir, filename)
        if os.path.exists(full_path):
            monthly_files.append(full_path)
        else:
            print(f"⚠️ 警告：月度文件 {filename} 不存在，已跳过")


    expected_count = len(target_months)
    actual_count = len(monthly_files)
    print(f"📁 共找到 {actual_count} 个有效月度文件（预期{expected_count}个）")
    if actual_count != expected_count:
        print(f"⚠️ 注意：实际文件数量与预期不符，可能影响统计完整性")

    return monthly_files

def parse_ip_port_file(file_path):

    relays = []
    filename = os.path.basename(file_path)

    try:
        with open(file_path, 'r', encoding='utf-8-sig') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()

                if not line:
                    continue

                if ':' not in line:
                    print(f"⚠️ 警告：{filename}（行{line_num}）格式无效：无冒号 → {line}")
                    continue

                ip, port = line.split(':', 1)

                if ip.count('.') != 3:
                    print(f"⚠️ 警告：{filename}（行{line_num}）IP无效 → {ip}")
                    continue

                if not port.isdigit():
                    print(f"⚠️ 警告：{filename}（行{line_num}）端口无效 → {port}")
                    continue

                relays.append({'ip': ip, 'port': port})

    except Exception as e:
        print(f"❌ 错误：解析 {filename} 时异常：{str(e)}")

    return relays

def process_single_month(file_path, relay_details, excluded_relays=frozenset()):


    filename = os.path.basename(file_path)
    month = filename.replace("monthly_unique_relays_", "").replace(".txt", "")
    print(f"🔄 开始处理：{month}")

    try:

        monthly_relays = parse_ip_port_file(file_path)
        monthly_relays = [
            relay for relay in monthly_relays
            if f"{relay['ip']}:{relay['port']}" not in excluded_relays
        ]
        total_relays = len(monthly_relays)


        if total_relays == 0:
            print(f"⏭️ {month}：无有效中继数据，跳过")
            return (month, None)


        stats = {
            'location': defaultdict(int),
            'org': defaultdict(int),
            'tor_version': defaultdict(int),
            'platform': defaultdict(int),
            'port': defaultdict(int)
        }
        missing_count = 0


        for relay in monthly_relays:
            relay_key = f"{relay['ip']}:{relay['port']}"
            if relay_key in relay_details:

                detail = relay_details[relay_key]
                stats['location'][detail['location']] += 1
                stats['org'][detail['org']] += 1
                stats['tor_version'][detail['tor_version']] += 1
                stats['platform'][detail['platform']] += 1
                stats['port'][detail['port']] += 1
            else:

                missing_count += 1


        result = {
            'total': total_relays,
            'missing': missing_count,

            'location': sorted(
                [(k, v, round(v/total_relays*100, 2)) for k, v in stats['location'].items()],
                key=lambda x: x[1], reverse=True
            ),
            'org': sorted(
                [(k, v, round(v/total_relays*100, 2)) for k, v in stats['org'].items()],
                key=lambda x: x[1], reverse=True
            ),
            'tor_version': sorted(
                [(k, v, round(v/total_relays*100, 2)) for k, v in stats['tor_version'].items()],
                key=lambda x: x[1], reverse=True
            ),
            'platform': sorted(
                [(k, v, round(v/total_relays*100, 2)) for k, v in stats['platform'].items()],
                key=lambda x: x[1], reverse=True
            ),
            'port': sorted(
                [(k, v, round(v/total_relays*100, 2)) for k, v in stats['port'].items()],
                key=lambda x: x[1], reverse=True
            )
        }


        print(f"✅ 完成处理：{month} | 总中继{total_relays}个 | 缺失详情{missing_count}个 | "
              f"location={len(result['location'])}种 | org={len(result['org'])}种 | "
              f"tor_version={len(result['tor_version'])}种 | platform={len(result['platform'])}种 | "
              f"port={len(result['port'])}种")

        return (month, result)

    except Exception as e:
        print(f"❌ {month} 处理失败：{str(e)}")
        return (month, None)

def save_statistics(results, output_file, start_year, start_month, end_year, end_month):

    try:
        with open(output_file, 'w', encoding='utf-8') as f:

            f.write("="*120 + "\n")
            f.write(f"                        中继属性完整分布统计报告（{start_year}-{start_month:02d} 至 {end_year}-{end_month:02d}）\n")
            f.write("说明：1. 所有属性值按出现次数降序排列，无数量限制；2. 占比基于月度总中继数计算\n")
            f.write("="*120 + "\n\n")


            sorted_months = sorted(results.keys(), key=lambda x: (x.split('-')[0], x.split('-')[1]))

            for month in sorted_months:
                stat_data = results[month]
                f.write(f"【月度：{month}】\n")
                f.write("-"*100 + "\n")


                if stat_data is None:
                    f.write("  状态：处理失败（无有效中继数据或解析错误）\n\n")
                    continue


                f.write(f"  一、基础统计\n")
                total = stat_data['total']
                missing = stat_data['missing']
                valid_rate = round((total - missing)/total * 100, 2) if total > 0 else 0
                f.write(f"     月度总中继数：{total} 个\n")
                f.write(f"     缺失详细信息数：{missing} 个（{round(missing/total*100, 2)}%）\n")
                f.write(f"     有效统计率：{valid_rate}%（{total - missing} 个中继可统计）\n\n")


                properties = [
                    ('location', '地理位置'),
                    ('org', '所属机构'),
                    ('tor_version', 'Tor版本'),
                    ('platform', '运行平台'),
                    ('port', '端口号')
                ]


                for prop_key, prop_name in properties:
                    prop_data = stat_data[prop_key]
                    f.write(f"  二、{prop_name}分布（共{len(prop_data)}种不同值）\n")

                    f.write(f"     {'序号':<6} {'属性值':<50} {'数量（个）':<12} {'占比（%）':<8}\n")
                    f.write(f"     {'-'*6} {'-'*50} {'-'*12} {'-'*8}\n")


                    for idx, (value, count, percent) in enumerate(prop_data, 1):

                        if len(str(value)) > 50:
                            value_display = str(value)[:47] + "..."
                        else:
                            value_display = str(value)

                        f.write(f"     {idx:<6} {value_display:<50} {count:<12} {percent:<8}\n")


                    f.write("\n")


                f.write("="*120 + "\n\n")

        print(f"\n📄 统计报告已保存至：{output_file}")
        print(f"📋 报告包含所有属性值的完整分布，无数量限制")

    except Exception as e:
        print(f"❌ 保存统计报告失败：{str(e)}")

def main():


    parser = argparse.ArgumentParser(description='统计中继属性分布')
    parser.add_argument('--base_dir', type=str, required=True,
                        help='月度文件所在目录')
    parser.add_argument('--exclude_relays', default="",
                        help='统计时排除的中继列表')
    parser.add_argument('--detail_files', type=str, nargs='+', required=True,
                        help='中继详细信息JSON文件路径（可指定多个）')
    parser.add_argument('--output_file', type=str, required=True,
                        help='统计结果输出文件')
    parser.add_argument('--start_year', type=int, required=True,
                        help='起始年份')
    parser.add_argument('--start_month', type=int, required=True,
                        help='起始月份')
    parser.add_argument('--end_year', type=int, required=True,
                        help='结束年份')
    parser.add_argument('--end_month', type=int, required=True,
                        help='结束月份')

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

    start_time = time.time()
    print("===== 中继属性完整分布统计程序（适配IP:port格式）=====\n")


    relay_details = load_relay_details(args.detail_files)
    if len(relay_details) == 0:
        print("❌ 错误：未加载到任何有效中继详细信息，程序退出")
        return


    monthly_files = get_monthly_files(args.base_dir, args.start_year, args.start_month, args.end_year, args.end_month)
    if len(monthly_files) == 0:
        print("❌ 错误：未找到任何有效月度文件，程序退出")
        return


    max_processes = min(cpu_count(), len(monthly_files))
    print(f"\n⚙️ 启动多进程处理：{max_processes} 个进程（CPU核心数：{cpu_count()}）")


    excluded_relays = frozenset()
    if args.exclude_relays:
        with open(args.exclude_relays, encoding="utf-8") as source:
            excluded_relays = frozenset(
                line.split("\t", 1)[0].strip().replace("_", ":")
                for line in source if line.strip() and not line.startswith("#")
            )
    process_func = partial(
        process_single_month, relay_details=relay_details, excluded_relays=excluded_relays
    )


    with Pool(processes=max_processes) as pool:

        result_list = pool.map(process_func, monthly_files)


    stat_results = dict(result_list)


    save_statistics(stat_results, args.output_file, args.start_year, args.start_month, args.end_year, args.end_month)


    elapsed_time = time.time() - start_time
    print(f"\n===== 处理完成 =====\n")
    print(f"⏱️  总耗时：{elapsed_time:.2f} 秒（约 {elapsed_time/60:.2f} 分钟）")
    print(f"📊 处理结果：共{len(stat_results)}个月份，其中{sum(1 for v in stat_results.values() if v is not None)}个月份处理成功")

if __name__ == "__main__":
    main()
