import os
import re
import glob
import json
import multiprocessing
import time
import argparse
from datetime import datetime, timedelta
from collections import defaultdict
from tqdm import tqdm


PROCESS_COUNT = min(multiprocessing.cpu_count(), 4)
CHUNK_SIZE = 300
FILE_TIMEOUT = 20
CHUNK_TIMEOUT = 300

def log_message(message, log_file):

    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    log_entry = f"[{timestamp}] {message}\n"
    print(log_entry.strip())
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(log_entry)

def extract_file_info(file_path):

    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read(8000)


        country_match = re.search(r'scanner_country\s*=\s*(.*?)\n', content, re.IGNORECASE)
        if not country_match:
            return None

        country = country_match.group(1).strip().upper()
        if country != 'US':
            return None


        tor_version_match = re.search(r'tor_version\s*=\s*(.*?)\n', content, re.IGNORECASE)
        if not tor_version_match:
            return (file_path, 'unknown_tor_version', None)


        software_version_match = re.search(r'software_version\s*=\s*(.*?)\n', content, re.IGNORECASE)
        if not software_version_match:
            return (file_path, tor_version_match.group(1).strip(), 'unknown_software_version')


        file_name = os.path.basename(file_path)
        period_match = re.search(r'(\d{4}-\d{2}-\d{2}-\d{2})-', file_name)
        if not period_match:
            return None


        tor_version = tor_version_match.group(1).strip()
        software_version = software_version_match.group(1).strip()
        version_combination = f"{software_version}:{tor_version}"

        return (period_match.group(1), version_combination)

    except Exception as e:
        return (file_path, f"解析错误", str(e))

def process_files_chunk(args):

    chunk_id, files_chunk = args
    chunk_results = []
    for i, file_path in enumerate(files_chunk):
        if i % 100 == 0:
            print(f"块{chunk_id} 处理到第{i}/{len(files_chunk)}个文件")

        start_time = time.time()
        result = None
        try:
            result = extract_file_info(file_path)
            if time.time() - start_time > FILE_TIMEOUT:
                result = (file_path, "超时错误", f"超过{FILE_TIMEOUT}秒")
        except Exception as e:
            result = (file_path, "处理异常", str(e))

        if result:
            chunk_results.append(result)
    return chunk_results

def split_files_into_chunks(files, chunk_size):

    for i in range(0, len(files), chunk_size):
        yield (i // chunk_size, files[i:i + chunk_size])

def collect_all_bandwidth_files(start_date, end_date, base_path, log_file):

    files = []
    current_date = start_date
    total_days = (end_date - start_date).days + 1

    log_message(f"开始收集 {start_date.strftime('%Y-%m-%d')} 至 {end_date.strftime('%Y-%m-%d')} 的带宽文件", log_file)
    log_message(f"使用 {PROCESS_COUNT} 个进程，每个进程处理 {CHUNK_SIZE} 个文件", log_file)

    for day in tqdm(range(total_days), desc="收集文件"):
        year_month = current_date.strftime("%Y-%m")
        day_str = current_date.strftime("%d")
        dir_path = os.path.join(base_path, f"bandwidths-{year_month}", day_str)

        if os.path.exists(dir_path):
            bandwidth_files = glob.glob(os.path.join(dir_path, "20[2-4][2-9]-[0-1][0-9]-[0-3][0-9]-[0-2][0-9]-*bandwidth-*"))
            files.extend(bandwidth_files)

        current_date += timedelta(days=1)

    log_message(f"共收集到 {len(files)} 个带宽文件", log_file)
    if files:
        sample_files = files[:10]
        log_message(f"文件样本（前10个）: {[os.path.basename(f) for f in sample_files]}", log_file)
    return files

def group_files_by_period(files, log_file):

    if not files:
        return defaultdict(lambda: defaultdict(int)), defaultdict(int)

    file_chunks = list(split_files_into_chunks(files, CHUNK_SIZE))
    log_message(f"文件分成 {len(file_chunks)} 个块，开始并行处理", log_file)

    results = []
    with multiprocessing.Pool(processes=PROCESS_COUNT) as pool:
        futures = [pool.apply_async(process_files_chunk, (chunk,))
                  for chunk in file_chunks]

        for i, future in enumerate(tqdm(futures, total=len(futures), desc="并行分析文件")):
            try:
                chunk_result = future.get(timeout=CHUNK_TIMEOUT)
                results.extend(chunk_result)
            except multiprocessing.TimeoutError:
                log_message(f"块{i}处理超时（超过{CHUNK_TIMEOUT}秒）", log_file)
            except Exception as e:
                log_message(f"块{i}处理错误: {str(e)}", log_file)


    period_data = defaultdict(lambda: defaultdict(int))
    period_us_total = defaultdict(int)
    errors = []
    us_files_count = 0

    for item in results:
        if not item or len(item) != 2:
            continue


        if re.match(r'^\d{4}-\d{2}-\d{2}-\d{2}$', item[0]) and ":" in item[1]:
            period, version_combination = item
            period_data[period][version_combination] += 1
            period_us_total[period] += 1
            us_files_count += 1
        else:

            errors.append(f"文件 {os.path.basename(item[0])}: {item[1]} {item[2] if len(item)>2 else ''}")

    log_message(f"共找到 {us_files_count} 个US机构的文件", log_file)
    log_message(f"处理完成，共 {len(errors)} 个错误（显示前50个）", log_file)
    for error in errors[:50]:
        log_message(error, log_file)

    log_message(f"共分析 {len(period_data)} 个时段的US文件", log_file)
    return period_data, period_us_total

def merge_periods(period_data, period_us_total, log_file):

    if not period_data:
        return []

    sorted_periods = sorted(period_data.keys())
    merged = []


    current_period = sorted_periods[0]
    current_versions = period_data[current_period]
    current_us_count = period_us_total[current_period]

    log_message("开始合并相同特征的时段", log_file)

    for period in sorted_periods[1:]:
        versions = period_data[period]
        us_count = period_us_total[period]


        if us_count == current_us_count and versions == current_versions:
            continue


        merged.append({
            'start_period': current_period,
            'end_period': sorted_periods[sorted_periods.index(period)-1],
            'us_count': current_us_count,
            'version_combinations': dict(current_versions),
            'duration_hours': sorted_periods.index(period) - sorted_periods.index(current_period)
        })


        current_period = period
        current_versions = versions
        current_us_count = us_count


    merged.append({
        'start_period': current_period,
        'end_period': sorted_periods[-1],
        'us_count': current_us_count,
        'version_combinations': dict(current_versions),
        'duration_hours': len(sorted_periods) - sorted_periods.index(current_period)
    })

    log_message(f"时段合并完成，从 {len(sorted_periods)} 个原始时段合并为 {len(merged)} 个时段", log_file)
    return merged

def save_results(merged_periods, output_file, log_file):

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(merged_periods, f, ensure_ascii=False, indent=2)
    log_message(f"结果已保存到: {output_file}", log_file)

def parse_date(date_string):

    return datetime.strptime(date_string, '%Y-%m-%d')

def main():
    parser = argparse.ArgumentParser(description="提取US机构版本组合信息")
    parser.add_argument("--start_date", type=parse_date, required=True,
                        help="开始日期，格式: YYYY-MM-DD")
    parser.add_argument("--end_date", type=parse_date, required=True,
                        help="结束日期，格式: YYYY-MM-DD")
    parser.add_argument("--base_path", type=str, required=True,
                        help="基础路径")
    parser.add_argument("--output_file", type=str, required=True,
                        help="输出JSON文件路径")
    parser.add_argument("--log_file", type=str, required=True,
                        help="日志文件路径")

    args = parser.parse_args()


    with open(args.log_file, 'w', encoding='utf-8') as f:
        f.write("US机构版本组合提取日志\n")


    files = collect_all_bandwidth_files(args.start_date, args.end_date, args.base_path, args.log_file)
    if not files:
        log_message("未找到任何带宽文件，程序退出", args.log_file)
        return


    period_data, period_us_total = group_files_by_period(files, args.log_file)
    if not period_data:
        log_message("未找到任何US机构的带宽文件，程序退出", args.log_file)
        return


    merged_periods = merge_periods(period_data, period_us_total, args.log_file)


    save_results(merged_periods, args.output_file, args.log_file)

    log_message("所有操作完成", args.log_file)

if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
