import os
import json
import re
import time
import argparse
from datetime import datetime, timedelta
from multiprocessing import Pool, cpu_count
from functools import partial

def log_debug(message, debug_log):

    with open(debug_log, 'a', encoding='utf-8') as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")

def load_relay_info(relay_info_file):

    try:
        with open(relay_info_file, 'r', encoding='utf-8-sig') as f:
            relays = json.load(f)

        relay_dict = {}
        for relay in relays:
            if 'ip' in relay and 'port' in relay:

                key = f"{relay['ip']}:{relay['port']}"
                relay_dict[key] = relay

        print(f"加载中继信息完成，共获取 {len(relay_dict)} 个中继")
        return relay_dict
    except Exception as e:
        error_msg = f"加载中继信息失败: {str(e)}"
        print(error_msg)
        return {}

def parse_relay_first_file(relay_first_file, debug_log):

    relay_first_months = {}

    try:
        with open(relay_first_file, 'r', encoding='utf-8-sig', errors='ignore') as f:
            lines = f.readlines()

        log_debug(f"开始解析 relay_first.txt，共 {len(lines)} 行", debug_log)

        for line_num, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue


            parts = line.split('\t')
            if len(parts) < 2:
                log_debug(f"relay_first.txt 行 {line_num} 格式错误（字段不足）: {line}", debug_log)
                continue


            ip_port_underscore = parts[0].strip()
            if '_' not in ip_port_underscore:
                log_debug(f"relay_first.txt 行 {line_num} IP:PORT格式错误: {ip_port_underscore}", debug_log)
                continue
            ip_port = ip_port_underscore.replace('_', ':')


            file_path = parts[1].strip()
            date_match = re.search(r'(\d{4}-\d{2})-(\d{2})', file_path)
            if not date_match:
                log_debug(f"relay_first.txt 行 {line_num} 未找到日期: {file_path}", debug_log)
                continue


            year_month = date_match.group(1)
            relay_first_months[ip_port] = year_month


            if line_num % 10000 == 0:
                log_debug(f"已解析 {line_num} 行，获取 {len(relay_first_months)} 个中继时间信息", debug_log)

        log_debug(f"完成解析 relay_first.txt，共获取 {len(relay_first_months)} 个中继的首次出现月份", debug_log)
        print(f"完成解析 relay_first.txt，共获取 {len(relay_first_months)} 个中继的首次出现月份")
        return relay_first_months
    except Exception as e:
        error_msg = f"解析 relay_first.txt 失败: {str(e)}"
        log_debug(error_msg, debug_log)
        print(error_msg)
        return {}

def get_previous_month(current_month):

    try:
        date_obj = datetime.strptime(current_month, '%Y-%m')
        first_day = date_obj.replace(day=1)
        previous_month = (first_day - timedelta(days=1)).strftime('%Y-%m')
        return previous_month
    except Exception as e:
        return None

def parse_distribution_file(distribution_file, debug_log):

    distribution_data = {}
    current_month = None
    current_property = None
    in_property_section = False

    try:
        with open(distribution_file, 'r', encoding='utf-8-sig', errors='ignore') as f:
            lines = f.readlines()

        log_debug(f"开始解析 distribution.txt，共 {len(lines)} 行", debug_log)

        for line_num, line in enumerate(lines, 1):
            original_line = line.rstrip('\n')
            stripped_line = line.strip()


            month_match = re.match(r'【月度：(\d{4}-\d{2})】', stripped_line)
            if month_match:
                current_month = month_match.group(1)

                distribution_data[current_month] = {
                    'location': {},
                    'org': {},
                    'port': {},
                    'tor_version': {},
                    'platform': {}
                }
                current_property = None
                in_property_section = False
                log_debug(f"开始解析月度数据: {current_month}", debug_log)
                continue


            if current_month:

                prop_patterns = [
                    ('location', r'二、地理位置分布（共(\d+)种不同值）'),
                    ('org', r'二、所属机构分布（共(\d+)种不同值）'),
                    ('port', r'二、端口号分布（共(\d+)种不同值）'),
                    ('tor_version', r'二、Tor版本分布（共(\d+)种不同值）'),
                    ('platform', r'二、运行平台分布（共(\d+)种不同值）')
                ]
                for prop, pattern in prop_patterns:
                    prop_match = re.search(pattern, stripped_line)
                    if prop_match:
                        current_property = prop
                        value_count = prop_match.group(1)
                        in_property_section = True
                        log_debug(f"开始解析 {current_property} 数据（共{value_count}种值）", debug_log)
                        break


            if in_property_section and stripped_line:
                if any(keyword in stripped_line for keyword in
                      ['序号', '属性值', '数量', '占比', '------', '======']):
                    continue


            if current_month and current_property and in_property_section and stripped_line:


                row_pattern = r'^\s*\d+\s+(.+?)\s+(\d+)\s+([\d.]+)'
                row_match = re.match(row_pattern, original_line.strip())

                if row_match:

                    value = row_match.group(1).strip()
                    value = re.sub(r'\.\.\.$', '', value)

                    count = int(row_match.group(2))
                    percentage = float(row_match.group(3))


                    distribution_data[current_month][current_property][value] = {
                        'count': count,
                        'percentage': percentage
                    }


                    if len(distribution_data[current_month][current_property]) % 100 == 0:
                        log_debug(f"{current_month}-{current_property} 已解析 {len(distribution_data[current_month][current_property])} 个值", debug_log)


        if distribution_data:
            sample_month = next(iter(distribution_data.keys()))
            log_debug(f"\n解析结果样本（{sample_month}）:", debug_log)
            for prop in ['location', 'org']:
                if distribution_data[sample_month][prop]:
                    sample_values = list(distribution_data[sample_month][prop].items())[:3]
                    log_debug(f"{prop} 前3个值: {sample_values}", debug_log)

        log_debug(f"完成解析 distribution.txt，共获取 {len(distribution_data)} 个月的分布数据", debug_log)
        print(f"完成解析 distribution.txt，共获取 {len(distribution_data)} 个月的分布数据")
        return distribution_data
    except Exception as e:
        error_msg = f"解析 distribution.txt 失败: {str(e)}"
        log_debug(error_msg, debug_log)
        print(error_msg)
        return {}

def process_relay(relay_item, relay_first_months, distribution_data):

    ip_port, relay_info = relay_item
    try:

        if ip_port not in relay_first_months:
            return None
        first_month = relay_first_months[ip_port]


        prev_month = get_previous_month(first_month)
        if not prev_month:
            return None


        if prev_month not in distribution_data:
            return None
        prev_dist = distribution_data[prev_month]


        location = relay_info.get('location', '未知').strip()
        org = relay_info.get('org', '未知').strip()
        port = relay_info.get('port', '未知').strip()
        tor_version = relay_info.get('tor_version', '未知').strip()
        platform = relay_info.get('platform', '未知').strip()


        def get_percentage(prop_data, value, prop_name):
            if not prop_data:
                return 0.0

            value_lower = value.lower()

            for key, data in prop_data.items():
                if key.lower() == value_lower:
                    return data['percentage']


            for key, data in prop_data.items():
                key_lower = key.lower()
                if value_lower in key_lower or key_lower in value_lower:
                    return data['percentage']


            if prop_name == 'location' and ',' in value:
                country = value.split(',')[0].strip().lower()
                for key, data in prop_data.items():
                    if country in key.lower():
                        return data['percentage']


            if prop_name == 'tor_version':
                main_version = re.match(r'(\d+\.\d+\.\d+)', value)
                if main_version:
                    main_version = main_version.group(1)
                    for key, data in prop_data.items():
                        if main_version in key:
                            return data['percentage']


            return 0.0


        location_percent = get_percentage(prev_dist['location'], location, 'location')
        org_percent = get_percentage(prev_dist['org'], org, 'org')
        port_percent = get_percentage(prev_dist['port'], port, 'port')
        tor_version_percent = get_percentage(prev_dist['tor_version'], tor_version, 'tor_version')
        platform_percent = get_percentage(prev_dist['platform'], platform, 'platform')


        return {
            'ip_port': ip_port,
            'feature': [
                location_percent,
                org_percent,
                port_percent,
                tor_version_percent,
                platform_percent
            ]
        }
    except Exception as e:
        return None

def test_single_relay(relay_ip_port, relay_dict, relay_first_months, distribution_data):

    print(f"\n===== 测试中继: {relay_ip_port} =====")
    if relay_ip_port not in relay_dict:
        print(f"错误：中继 {relay_ip_port} 不在中继信息中")
        return

    relay_info = relay_dict[relay_ip_port]
    print(f"中继属性: {json.dumps(relay_info, ensure_ascii=False, indent=2)}")


    if relay_ip_port not in relay_first_months:
        print(f"错误：中继 {relay_ip_port} 不在 relay_first.txt 中")
        return
    first_month = relay_first_months[relay_ip_port]
    print(f"首次出现月份: {first_month}")


    prev_month = get_previous_month(first_month)
    print(f"上一个月: {prev_month}")


    if prev_month not in distribution_data:
        print(f"错误：上一个月 {prev_month} 无分布数据")
        return
    print(f"上一个月 {prev_month} 分布数据:")
    prev_dist = distribution_data[prev_month]
    for prop in ['location', 'org', 'tor_version', 'platform']:
        count = len(prev_dist[prop])
        print(f"  {prop}: {count} 种不同值")
        if count > 0:
            sample = list(prev_dist[prop].items())[:2]
            print(f"    样本: {sample}")


    print(f"\n属性匹配示例:")
    location = relay_info.get('location', '未知')
    if prev_dist['location']:
        for key, data in prev_dist['location'].items():
            if location.lower() in key.lower() or key.lower() in location.lower():
                print(f"  location: {location} → {key}（占比: {data['percentage']}%）")
                break

def main():

    parser = argparse.ArgumentParser(description='提取中继特征值')
    parser.add_argument('--relay_info_file', type=str, required=True,
                        help='中继信息JSON文件路径')
    parser.add_argument('--relay_first_file', type=str, required=True,
                        help='中继首次出现时间文件路径')
    parser.add_argument('--distribution_file', type=str, required=True,
                        help='分布数据文件路径')
    parser.add_argument('--output_file', type=str, required=True,
                        help='输出文件路径')
    parser.add_argument('--debug_log', type=str, required=True,
                        help='调试日志文件路径')

    args = parser.parse_args()


    if os.path.exists(args.debug_log):
        os.remove(args.debug_log)

    start_time = time.time()
    log_debug("===== 启动中继特征提取程序 =====", args.debug_log)
    print("===== 启动中继特征提取程序 =====")


    relay_dict = load_relay_info(args.relay_info_file)
    if not relay_dict:
        print("错误：未加载到任何中继信息，程序退出")
        return
    relay_items = list(relay_dict.items())


    relay_first_months = parse_relay_first_file(args.relay_first_file, args.debug_log)
    if not relay_first_months:
        print("错误：未解析到任何中继时间信息，程序退出")
        return


    distribution_data = parse_distribution_file(args.distribution_file, args.debug_log)
    if not distribution_data:
        print("错误：未解析到任何分布数据，程序退出")
        return


    process_count = min(max(1, cpu_count() // 2), 16)
    log_debug(f"启动 {process_count} 个进程处理 {len(relay_items)} 个中继", args.debug_log)
    print(f"启动 {process_count} 个进程处理 {len(relay_items)} 个中继...")


    process_func = partial(
        process_relay,
        relay_first_months=relay_first_months,
        distribution_data=distribution_data
    )


    with Pool(processes=process_count) as pool:
        chunksize = max(1, len(relay_items) // (process_count * 4))
        results = pool.map(process_func, relay_items, chunksize=chunksize)


    valid_results = [res for res in results if res is not None]

    non_zero_count = sum(1 for res in valid_results if any(p != 0.0 for p in res['feature']))


    try:
        with open(args.output_file, 'w', encoding='utf-8') as f:
            json.dump(valid_results, f, ensure_ascii=False, indent=2)


        summary = f"""
        处理完成汇总：
        - 总中继数：{len(relay_items)}
        - 成功处理：{len(valid_results)}
        - 特征非全零：{non_zero_count}
        - 结果已保存至：{args.output_file}
        """
        log_debug(summary, args.debug_log)
        print(summary)
    except Exception as e:
        error_msg = f"保存结果失败: {str(e)}"
        log_debug(error_msg, args.debug_log)
        print(error_msg)


    elapsed_time = time.time() - start_time
    time_msg = f"总耗时：{elapsed_time:.2f} 秒（{elapsed_time/60:.2f} 分钟）"
    log_debug(time_msg, args.debug_log)
    print(time_msg)

if __name__ == "__main__":
    main()
