import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import os
import re
import json
import glob
import bisect
import gc
import resource
import argparse
from functools import lru_cache
from datetime import datetime, timedelta
from tqdm import tqdm
import multiprocessing as mp
from multiprocessing import TimeoutError
import numpy as np


BATCH_SIZE = 1000
HOURS_IN_30_DAYS = 30 * 24


FEATURES = ["bw", "bw_mean", "bw_median", "desc_bw_avg", "desc_bw_bur", "desc_bw_obs_last", "error_num"]
ERROR_FEATURES = ["error_circ", "error_destination", "error_misc", "error_second_relay", "error_stream"]
INSTITUTIONS = ["US1", "US2", "US3", "AT", "DE", "SE"]
FEATURE_DIM = len(INSTITUTIONS) * len(FEATURES)
TOTAL_FEATURE_SIZE = HOURS_IN_30_DAYS * FEATURE_DIM
PROCESS_COUNT = max(2, mp.cpu_count() - 2)


GLOBAL_FILE_TIME_INDEX = {}
GLOBAL_SORTED_TIMES = []


def load_processing_state():

    return {}

def save_processing_state(state):

    pass

def infer_bandwidth_dirs_from_relay_file(relay_file_path):


    filename = os.path.basename(relay_file_path)
    match = re.search(r'(\d{4})_(\d{2})', filename)
    if match:
        year = int(match.group(1))
        month = int(match.group(2))


        base_path = os.path.dirname(os.path.dirname(os.path.dirname(relay_file_path)))
        dataset_path = os.path.join(base_path, "..", "dataset")
        dataset_path = os.path.abspath(dataset_path)


        dirs = [
            os.path.join(dataset_path, f"bandwidths-{year}-{month:02d}"),
            os.path.join(dataset_path, f"bandwidths-{year}-{month+1:02d}" if month < 12 else f"bandwidths-{year+1}-01")
        ]
        return dirs
    else:

        base_path = ""
        return [
            os.path.join(base_path, "bandwidths-2024-12"),
            os.path.join(base_path, "bandwidths-2025-01")
        ]

def init_global_variables(bandwidth_dirs):

    global GLOBAL_FILE_TIME_INDEX, GLOBAL_SORTED_TIMES


    build_global_file_index(bandwidth_dirs)


    GLOBAL_SORTED_TIMES = sorted(GLOBAL_FILE_TIME_INDEX.keys())

def build_global_file_index(bandwidth_dirs):

    global GLOBAL_FILE_TIME_INDEX


    GLOBAL_FILE_TIME_INDEX = {}


    for dir_path in bandwidth_dirs:
        if os.path.exists(dir_path):

            for root, dirs, files in os.walk(dir_path):
                for file_name in files:

                    time_match = re.search(r'(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})', file_name)
                    if time_match:
                        try:
                            file_time = datetime.strptime(time_match.group(1), "%Y-%m-%d-%H-%M-%S")
                            file_path = os.path.join(root, file_name)

                            if file_time not in GLOBAL_FILE_TIME_INDEX:
                                GLOBAL_FILE_TIME_INDEX[file_time] = []
                            GLOBAL_FILE_TIME_INDEX[file_time].append(file_path)
                        except ValueError:
                            continue

def load_us_institution_mapping(us_institution_mapping):
    us_data = {}
    if os.path.exists(us_institution_mapping):
        try:
            with open(us_institution_mapping, 'r', encoding='utf-8') as f:
                mapping = json.load(f)
            for inst, logs in mapping.items():
                if inst not in ["US1", "US2", "US3"]:
                    continue
                us_data[inst] = []
                for log in logs:
                    try:
                        start_dt = datetime.strptime(log["start_period"], '%Y-%m-%d-%H')
                        end_dt = datetime.strptime(log["end_period"], '%Y-%m-%d-%H')
                        end_dt += timedelta(hours=1) - timedelta(seconds=1)
                        us_data[inst].append({"start_dt": start_dt, "end_dt": end_dt, "version": log["version_combination"]})
                    except:
                        continue
        except:
            pass
    return us_data


def get_processed_ips(output_base_path):
    processed_ips = set()
    for file in glob.glob(os.path.join(output_base_path, "relays_features_batch_*.json")):
        try:
            with open(file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for relay in data:
                    processed_ips.add(relay["ip_port"])
        except:
            continue
    return processed_ips

def supplement_from_previous_months(relays, processed_ips, output_base_path):
    target_ips = {r["ip_port"] for r in relays} - processed_ips
    if not target_ips:
        return processed_ips

    print(f"尝试从之前的月份(2025_01 - 2025_12)中补充缺失的中继数据...")

    dirs = ["" for m in range(1, 13)]

    file_to_ips = {}
    ip_to_file = {}
    for d in dirs:
        if not os.path.exists(d): continue
        for f in glob.glob(os.path.join(d, "relays_features_batch_*.json")):
            try:
                with open(f, 'r', encoding='utf-8') as file:
                    data = json.load(file)
                    for item in data:
                        ip = item["ip_port"]
                        if ip in target_ips and ip not in ip_to_file:
                            ip_to_file[ip] = f
                            file_to_ips.setdefault(f, set()).add(ip)
            except:
                pass

    if not ip_to_file:
        print("未在之前的月份中找到任何可补充的中继数据。")
        return processed_ips

    print(f"在之前的月份中找到了 {len(ip_to_file)} 个中继，正在提取并写入...")

    current_batch = []
    batch_number = 9000

    existing_batches = glob.glob(os.path.join(output_base_path, "relays_features_batch_*.json"))
    if existing_batches:
        nums = []
        for b in existing_batches:
            m = re.search(r'batch_(\d+)', b)
            if m: nums.append(int(m.group(1)))
        if nums:
            batch_number = max(nums) + 1

    for f, ips in file_to_ips.items():
        try:
            with open(f, 'r', encoding='utf-8') as file:
                data = json.load(file)
                for item in data:
                    if item["ip_port"] in ips:
                        current_batch.append(item)
                        processed_ips.add(item["ip_port"])

                        if len(current_batch) >= BATCH_SIZE:
                            batch_file = os.path.join(output_base_path, f"relays_features_batch_{batch_number}.json")
                            with open(batch_file, 'w', encoding='utf-8') as out_f:
                                json.dump(current_batch, out_f, ensure_ascii=False, indent=2)
                            current_batch = []
                            batch_number += 1
        except:
            pass

    if current_batch:
        batch_file = os.path.join(output_base_path, f"relays_features_batch_{batch_number}.json")
        with open(batch_file, 'w', encoding='utf-8') as out_f:
            json.dump(current_batch, out_f, ensure_ascii=False, indent=2)

    print(f"补充完成，共补充了 {len(ip_to_file)} 个中继的数据。")
    return processed_ips


def parse_relays(file_path):

    relays = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except Exception as e:
        print(f"读取中继文件失败: {str(e)}")
        return relays

    relay_sections = re.split(r'-{100,}', content)
    relay_id = 0
    for section in tqdm(relay_sections, desc="解析中继"):
        section = section.strip()
        if not section:
            continue
        relay_id += 1

        relay_match = re.search(r'中继: (.*?)\n', section)
        if not relay_match:
            continue
        ip_port = relay_match.group(1).strip()

        range_match = re.search(r'30天共识范围: 从(.*?)到(.*?)$', section, re.MULTILINE)
        if not range_match:
            start_30d = datetime.now()
            end_30d = start_30d + timedelta(days=30)
        else:
            try:
                start_30d = datetime.strptime(range_match.group(1), '%Y-%m-%d-%H-%M-%S')
                end_30d = datetime.strptime(range_match.group(2), '%Y-%m-%d-%H-%M-%S')
            except:
                start_30d = datetime.now()
                end_30d = start_30d + timedelta(days=30)

        fp_time_ranges = []
        target_fingerprint = None
        lines = [line.strip() for line in section.split('\n') if line.strip()]
        for line in lines:
            if "至" in line and ":" in line:
                try:
                    time_part, fp = line.split(':', 1)
                    fp = fp.strip()
                    if fp == "无指纹":
                        continue
                    start_str, end_str = [t.strip() for t in time_part.split('至')]
                    start = datetime.strptime(start_str, '%Y-%m-%d-%H-%M-%S')
                    end = datetime.strptime(end_str, '%Y-%m-%d-%H-%M-%S')
                    fp_time_ranges.append((start, end, fp))
                    target_fingerprint = fp
                except:
                    continue

        is_all_no_fingerprint = len(fp_time_ranges) == 0
        if is_all_no_fingerprint:
            target_fingerprint = "NO_FINGERPRINT"

        relays.append({
            "ip_port": ip_port,
            "start_30d": start_30d,
            "end_30d": end_30d,
            "fp_time_ranges": fp_time_ranges,
            "target_fingerprint": target_fingerprint,
            "start_ts": start_30d.replace(minute=0, second=0, microsecond=0).timestamp(),
            "relay_id": relay_id
        })

    print(f"共加载 {len(relays)} 个中继")
    return relays


def collect_relevant_files(relay):

    if relay["target_fingerprint"] == "NO_FINGERPRINT":
        return []

    time_ranges = relay["fp_time_ranges"]
    if not time_ranges:
        return []

    relevant_files = []
    for (start, end, _) in time_ranges:
        left = bisect.bisect_left(GLOBAL_SORTED_TIMES, start)
        right = bisect.bisect_right(GLOBAL_SORTED_TIMES, end)
        for i in range(left, right):
            file_time = GLOBAL_SORTED_TIMES[i]
            relevant_files.extend(GLOBAL_FILE_TIME_INDEX[file_time])

    return list(set(relevant_files))


REGEX_BW_LINE = re.compile(r'^bw=')
REGEX_NODE_ID = re.compile(r'node_id=([A-Fa-f0-9\s]+)')
REGEX_COUNTRY = re.compile(r'scanner_country=(.*?)\n')
REGEX_SW_VERSION = re.compile(r'software_version=(.*?)\n')
REGEX_TOR_VERSION = re.compile(r'tor_version=(.*?)\n')
REGEX_FEATURES = {feat: re.compile(rf'{feat}=(\d+)') for feat in FEATURES[:-1]}
REGEX_ERRORS = {err: re.compile(rf'{err}=(\d+)') for err in ERROR_FEATURES}


def process_bandwidth_file(args):

    file_path, relay, us_data = args
    target_fingerprint = relay["target_fingerprint"]
    results = []

    try:
        file_name = os.path.basename(file_path)
        date_str = file_name.split("bandwidth-")[0].rstrip('-')
        try:
            file_time = datetime.strptime(date_str, '%Y-%m-%d-%H-%M-%S')
            file_hour = file_time.replace(minute=0, second=0, microsecond=0)
            file_ts = file_hour.timestamp()
        except:
            return results


        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
        except:
            return results

        if not content or '=====' not in content:
            return results
        header_part, data_part = content.split('=====', 1)

        country_match = REGEX_COUNTRY.search(header_part)
        if not country_match:
            return results
        country = country_match.group(1).strip()
        if country not in ['US', 'AT', 'DE', 'SE']:
            return results

        institution = None
        if country == 'US':
            sw_match = REGEX_SW_VERSION.search(header_part)
            tor_match = REGEX_TOR_VERSION.search(header_part)
            if not sw_match or not tor_match:
                return results
            file_version = f"{sw_match.group(1).strip()}:{tor_match.group(1).strip()}"
            for inst in ["US1", "US2", "US3"]:
                for period in us_data.get(inst, []):
                    if period["start_dt"] <= file_time <= period["end_dt"] and period["version"] == file_version:
                        institution = inst
                        break
                if institution:
                    break
        else:
            institution = country

        if not institution or institution not in INSTITUTIONS:
            return results
        inst_idx = INSTITUTIONS.index(institution)

        for line in data_part.split('\n'):
            line = line.strip()
            if not REGEX_BW_LINE.match(line):
                continue

            fp_match = REGEX_NODE_ID.search(line)
            if not fp_match:
                continue
            fp = fp_match.group(1).replace(' ', '').upper()
            if fp != target_fingerprint:
                continue

            feat_values = [0] * len(FEATURES)
            for i, feat in enumerate(FEATURES[:-1]):
                m = REGEX_FEATURES[feat].search(line)
                if m:
                    feat_values[i] = int(m.group(1))
            error_sum = 0
            for err in ERROR_FEATURES:
                m = REGEX_ERRORS[err].search(line)
                if m:
                    error_sum += int(m.group(1))
            feat_values[-1] = error_sum

            in_range = False
            for (fp_start, fp_end, _) in relay["fp_time_ranges"]:
                if fp_start <= file_hour <= fp_end:
                    in_range = True
                    break
            if not in_range:
                continue

            raw_hour_diff = int((file_ts - relay["start_ts"]) / 3600)
            consensus_hour_diff = raw_hour_diff + 1
            if consensus_hour_diff < 0 or consensus_hour_diff >= HOURS_IN_30_DAYS:
                continue

            for i in range(len(FEATURES)):
                dim_pos = inst_idx * len(FEATURES) + i
                global_idx = consensus_hour_diff * FEATURE_DIM + dim_pos
                if 0 <= global_idx < TOTAL_FEATURE_SIZE:
                    results.append((global_idx, feat_values[i]))

    except Exception as e:

        if "permission denied" in str(e).lower() or "not found" in str(e).lower():
            print(f"文件 {os.path.basename(file_path)} 错误: {str(e)}")

    return results


def process_single_relay(relay, us_data, global_pool):

    if relay["target_fingerprint"] == "NO_FINGERPRINT":
        return {
            "ip_port": relay["ip_port"],
            "relay_id": relay["relay_id"],
            "features": [[0]*FEATURE_DIM for _ in range(HOURS_IN_30_DAYS)]
        }

    relevant_files = collect_relevant_files(relay)
    total_files = len(relevant_files)

    if total_files == 0:
        return {
            "ip_port": relay["ip_port"],
            "relay_id": relay["relay_id"],
            "features": [[0]*FEATURE_DIM for _ in range(HOURS_IN_30_DAYS)]
        }


    if total_files > 2000:
        BATCH_FILE_SIZE = 500
    elif total_files > 1000:
        BATCH_FILE_SIZE = 800
    else:
        BATCH_FILE_SIZE = 1000

    features_np = np.zeros((HOURS_IN_30_DAYS, FEATURE_DIM), dtype=np.int32)


    for i in range(0, total_files, BATCH_FILE_SIZE):
        batch_start = i
        batch_end = min(i + BATCH_FILE_SIZE, total_files)
        batch_files = relevant_files[batch_start:batch_end]
        tasks = [(f, relay, us_data) for f in batch_files]

        try:

            with tqdm(total=len(batch_files),
                      desc=f"中继 {relay['relay_id']} (批次 {batch_start//BATCH_FILE_SIZE + 1})",
                      leave=False) as pbar:
                batch_results = []
                for result in global_pool.imap_unordered(process_bandwidth_file, tasks):
                    batch_results.append(result)
                    pbar.update(1)
        except TimeoutError:
            print(f"中继 {relay['relay_id']} 批次超时，跳过")
            continue
        except Exception as e:
            print(f"中继 {relay['relay_id']} 批次错误: {str(e)}")
            continue


        for file_results in batch_results:
            for global_idx, value in file_results:
                hour = global_idx // FEATURE_DIM
                dim = global_idx % FEATURE_DIM
                features_np[hour, dim] = value


    del relevant_files
    gc.collect()

    return {
        "ip_port": relay["ip_port"],
        "relay_id": relay["relay_id"],
        "features": features_np.tolist()
    }


def main():

    parser = argparse.ArgumentParser(description='提取带宽特征')
    parser.add_argument('--relay-file', type=str, required=True,
                      help='中继文件路径')
    parser.add_argument('--output-base-path', type=str, required=True,
                      help='输出文件基础路径')
    parser.add_argument('--us-institution-mapping', type=str, required=True,
                      help='美国机构映射文件路径')
    parser.add_argument('--force-reprocess', action='store_true',
                      help='强制重新处理所有中继，忽略已处理状态')
    parser.add_argument('--target-relay', type=str, default=None,
                      help='目标中继IP:端口，例如 209.141.37.94:9001，如果指定则只处理该中继')


    args = parser.parse_args()


    bandwidth_dirs = infer_bandwidth_dirs_from_relay_file(args.relay_file)


    init_global_variables(bandwidth_dirs)

    os.makedirs(args.output_base_path, exist_ok=True)


    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    new_limit = min(4096, hard)
    resource.setrlimit(resource.RLIMIT_NOFILE, (new_limit, hard))

    us_data = load_us_institution_mapping(args.us_institution_mapping)
    processed_ips = get_processed_ips(args.output_base_path)


    relays = parse_relays(args.relay_file)
    if not relays:
        print("无中继数据，退出")
        return

    if not args.force_reprocess:
        processed_ips = supplement_from_previous_months(relays, processed_ips, args.output_base_path)


    if args.target_relay:
        target_relays = [relay for relay in relays if relay["ip_port"] == args.target_relay]
        if not target_relays:
            print(f"未找到目标中继 {args.target_relay}")
            return
        relays = target_relays
        print(f"只处理目标中继: {args.target_relay}")


    if args.force_reprocess:
        unprocessed_relays = relays
        print(f"强制重新处理所有 {len(unprocessed_relays)} 个中继")
    else:
        unprocessed_relays = [r for r in relays if r["ip_port"] not in processed_ips]
        print(f"已处理 {len(processed_ips)} 个中继，还需处理 {len(unprocessed_relays)} 个中继")

    total_relays = len(relays)
    total_unprocessed = len(unprocessed_relays)

    if not unprocessed_relays:
        return


    global_pool = mp.Pool(processes=PROCESS_COUNT)
    current_batch = []
    batch_number = 0


    for relay in tqdm(unprocessed_relays, desc="处理中继"):
        try:

            if global_pool._state != mp.pool.RUN:
                print("进程池异常，重建...")
                global_pool.terminate()
                global_pool = mp.Pool(processes=PROCESS_COUNT)

            relay_result = process_single_relay(relay, us_data, global_pool)
            current_batch.append(relay_result)
            processed_ips.add(relay["ip_port"])


            if args.target_relay and relay["ip_port"] == args.target_relay:
                target_relay_file = os.path.join(args.output_base_path, f"relay_{args.target_relay.replace(':', '_')}_features.json")
                with open(target_relay_file, 'w', encoding='utf-8') as f:
                    json.dump(relay_result, f, ensure_ascii=False, indent=2)
                print(f"目标中继 {args.target_relay} 的特征已单独保存至: {target_relay_file}")

            if len(current_batch) >= BATCH_SIZE:
                batch_file = os.path.join(args.output_base_path, f"relays_features_batch_{batch_number}.json")
                with open(batch_file, 'w', encoding='utf-8') as f:
                    json.dump(current_batch, f, ensure_ascii=False, indent=2)
                current_batch = []
                batch_number += 1

        except Exception as e:
            print(f"中继 {relay['relay_id']} 处理失败：{str(e)}，跳过")
            continue


    if current_batch:
        batch_file = os.path.join(args.output_base_path, f"relays_features_batch_{batch_number}.json")
        with open(batch_file, 'w', encoding='utf-8') as f:
            json.dump(current_batch, f, ensure_ascii=False, indent=2)


    global_pool.terminate()


if __name__ == "__main__":
    main()
