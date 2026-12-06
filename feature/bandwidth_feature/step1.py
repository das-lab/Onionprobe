import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import os
import re
import json
import glob
from functools import lru_cache
from datetime import datetime, timedelta
from tqdm import tqdm
import multiprocessing as mp
from multiprocessing import Manager


BATCH_SIZE = 1000
STATE_FILE = ""
BANDWIDTH_BASE_PATH = ""
MAPPING_FILE_PATH = ""
OUTPUT_BASE_PATH = ""
US_INSTITUTION_MAPPING = ""
HOURS_IN_30_DAYS = 30 * 24


TIME_GROUPS = {
    "group1": {
        "start": datetime(2024, 12, 1),
        "end": datetime(2025, 1, 31, 23, 59, 59)
    },
    "group2": {
        "start": datetime(2025, 2, 1),
        "end": datetime(2025, 3, 31, 23, 59, 59)
    },
    "group3": {
        "start": datetime(2025, 4, 1),
        "end": datetime(2025, 6, 30, 23, 59, 59)
    }
}


FEATURES = [
    "bw", "bw_mean", "bw_median", "desc_bw_avg", "desc_bw_bur",
    "desc_bw_obs_last", "error_num"
]
ERROR_FEATURES = [
    "error_circ", "error_destination", "error_misc",
    "error_second_relay", "error_stream"
]
INSTITUTIONS = ["US1", "US2", "US3", "AT", "DE", "SE"]
FEATURE_DIM = len(INSTITUTIONS) * len(FEATURES)
TOTAL_FEATURE_SIZE = HOURS_IN_30_DAYS * FEATURE_DIM
PROCESS_COUNT = max(2, mp.cpu_count() - 1)


GROUP_DIRS = {}


def init_worker(processed_count, total_files, features):

    global processed_files_count, total_relevant_files, shared_features
    processed_files_count = processed_count
    total_relevant_files = total_files
    shared_features = features


def load_processing_state():

    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, 'r', encoding='utf-8') as f:
                state = json.load(f)
            return state.get("last_processed_index", -1)
        except:
            pass
    return -1


def save_processing_state(last_index):

    try:
        with open(STATE_FILE, 'w', encoding='utf-8') as f:
            json.dump({
                "last_processed_index": last_index,
                "updated_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }, f, ensure_ascii=False, indent=2)
    except:
        pass


def get_processed_ips():

    processed_ips = set()
    batch_files = glob.glob(os.path.join(OUTPUT_BASE_PATH, "relays_features_batch_*.json"))

    for file in batch_files:
        try:
            with open(file, 'r', encoding='utf-8') as f:
                batch_data = json.load(f)
            for relay in batch_data:
                processed_ips.add(relay["ip_port"])
        except:
            continue
    return processed_ips


def load_us_institution_mapping():
    us_data = {}
    if os.path.exists(US_INSTITUTION_MAPPING):
        try:
            with open(US_INSTITUTION_MAPPING, 'r', encoding='utf-8') as f:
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
                        us_data[inst].append({
                            "start_dt": start_dt,
                            "end_dt": end_dt,
                            "version": log["version_combination"]
                        })
                    except:
                        continue
        except:
            pass
    return us_data


def classify_relay_group(relay):


    if relay["target_fingerprint"] == "NO_FINGERPRINT":
        return "group4"


    fp_ranges = relay["fp_time_ranges"]
    groups = set()


    for (start, end, _) in fp_ranges:
        for group_name, time_range in TIME_GROUPS.items():

            if not (end < time_range["start"] or start > time_range["end"]):
                groups.add(group_name)


    if len(groups) == 1:
        return groups.pop()
    else:
        return "group4"


def get_group_bandwidth_dirs(group_name):

    group_range = TIME_GROUPS[group_name]
    start_year, start_month = group_range["start"].year, group_range["start"].month
    end_year, end_month = group_range["end"].year, group_range["end"].month

    dirs = []
    current_year, current_month = start_year, start_month


    while (current_year, current_month) <= (end_year, end_month):
        dir_name = f"bandwidths-{current_year}-{current_month:02d}"
        dir_path = os.path.join(BANDWIDTH_BASE_PATH, dir_name)
        if os.path.isdir(dir_path):
            dirs.append(dir_path)


        current_month += 1
        if current_month > 12:
            current_month = 1
            current_year += 1

    return dirs


def get_all_relays_info():

    all_relays = []
    try:
        with open(MAPPING_FILE_PATH, 'r', encoding='utf-8') as f:
            content = f.read()
    except:
        return all_relays

    relay_sections = re.split(r'-{100,}', content)
    relay_id = 0

    for section in relay_sections:
        section = section.strip()
        if not section:
            continue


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
            print(f"中继 {ip_port} 所有时段均无指纹，将生成全0特征")
        else:
            print(f"中继 {ip_port} 存在有效指纹时段，将正常处理")


        relay_info = {
            "ip_port": ip_port,
            "start_30d": start_30d,
            "end_30d": end_30d,
            "fp_time_ranges": fp_time_ranges,
            "target_fingerprint": target_fingerprint,
            "start_ts": start_30d.replace(minute=0, second=0, microsecond=0).timestamp(),
            "id": relay_id
        }


        relay_info["group"] = classify_relay_group(relay_info)
        all_relays.append(relay_info)
        relay_id += 1

    print(f"\n共加载 {len(all_relays)} 个中继（包含全无指纹中继）")
    return all_relays


def is_file_relevant(file_time, relay):

    for (fp_start, fp_end, _) in relay["fp_time_ranges"]:
        if fp_start <= file_time <= fp_end:
            return True
    return False


@lru_cache(maxsize=10000)
def read_bandwidth_file(file_path):

    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    except:
        return ""


def collect_relevant_files(relay, current_group=None):

    if relay["target_fingerprint"] == "NO_FINGERPRINT":
        return []

    print(f"为中继 {relay['ip_port']} 收集相关带宽文件...")
    relevant_files = []


    if current_group in GROUP_DIRS:
        ym_dirs = GROUP_DIRS[current_group]
    else:
        ym_dirs = glob.glob(os.path.join(BANDWIDTH_BASE_PATH, "bandwidths-*"))

    for ym_dir in tqdm(ym_dirs, desc=f"收集年月目录（中继 {relay['ip_port']}）"):
        if not os.path.isdir(ym_dir):
            continue
        day_dirs = glob.glob(os.path.join(ym_dir, "*"))
        for day_dir in day_dirs:
            if not os.path.isdir(day_dir):
                continue
            files = glob.glob(os.path.join(day_dir, "*bandwidth-*"))
            for file in files:
                file_name = os.path.basename(file)
                date_str = file_name.split("bandwidth-")[0].rstrip('-')
                try:
                    file_time = datetime.strptime(date_str, '%Y-%m-%d-%H-%M-%S')
                except:
                    continue
                if is_file_relevant(file_time, relay):
                    relevant_files.append(file)

    print(f"中继 {relay['ip_port']} 共收集到 {len(relevant_files)} 个相关文件")
    return relevant_files


def process_bandwidth_file(args):

    file_path, relay, us_data = args
    file_name = os.path.basename(file_path)
    target_fingerprint = relay["target_fingerprint"]
    results = []

    try:

        date_str = file_name.split("bandwidth-")[0].rstrip('-')
        try:
            file_time = datetime.strptime(date_str, '%Y-%m-%d-%H-%M-%S')
            file_hour = file_time.replace(minute=0, second=0, microsecond=0)
            file_ts = file_hour.timestamp()
        except:
            return results


        content = read_bandwidth_file(file_path)
        if not content:
            return results

        if '=====' not in content:
            return results
        header_part, data_part = content.split('=====', 1)


        country_match = re.search(r'scanner_country=(.*?)\n', header_part)
        if not country_match:
            return results
        country = country_match.group(1).strip()
        if country not in ['US', 'AT', 'DE', 'SE']:
            return results


        institution = None
        if country == 'US':
            sw_version = re.search(r'software_version=(.*?)\n', header_part)
            tor_version = re.search(r'tor_version=(.*?)\n', header_part)
            if not sw_version or not tor_version:
                return results
            file_version = f"{sw_version.group(1).strip()}:{tor_version.group(1).strip()}"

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
            if not line.startswith('bw='):
                continue


            fp_match = re.search(r'node_id=\$([A-Fa-f0-9\s]+)', line)
            if not fp_match:
                continue
            fp = fp_match.group(1).replace(' ', '').upper()


            if fp != target_fingerprint:
                continue


            feat_values = [0] * len(FEATURES)

            for i, feat in enumerate(FEATURES[:-1]):
                m = re.search(rf'{feat}=(\d+)', line)
                if m:
                    feat_values[i] = int(m.group(1))

            error_sum = 0
            for error_feat in ERROR_FEATURES:
                m = re.search(rf'{error_feat}=(\d+)', line)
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
        print(f"处理文件 {file_path} 出错: {str(e)}")

    return results


def process_single_relay(relay, us_data, relevant_files):


    if relay["target_fingerprint"] == "NO_FINGERPRINT":
        print(f"中继 {relay['ip_port']} 全时段无指纹，生成全0特征")
        zero_features = [[0 for _ in range(FEATURE_DIM)] for _ in range(HOURS_IN_30_DAYS)]
        return {
            "ip_port": relay["ip_port"],
            "features": zero_features
        }


    total_files = len(relevant_files)
    if total_files == 0:
        print(f"中继 {relay['ip_port']} 无相关文件，生成默认特征")
        default_features = [[0 for _ in range(FEATURE_DIM)] for _ in range(HOURS_IN_30_DAYS)]
        return {
            "ip_port": relay["ip_port"],
            "features": default_features
        }

    print(f"中继 {relay['ip_port']} 开始处理 {total_files} 个文件...")
    tasks = [(f, relay, us_data) for f in relevant_files]


    with mp.Pool(processes=PROCESS_COUNT) as pool:
        results = list(tqdm(
            pool.imap_unordered(process_bandwidth_file, tasks),
            total=total_files,
            desc=f"处理中继 {relay['ip_port']} 的文件"
        ))


    features_list = [[0] * FEATURE_DIM for _ in range(HOURS_IN_30_DAYS)]
    for file_results in results:
        for global_idx, value in file_results:
            hour = global_idx // FEATURE_DIM
            dim = global_idx % FEATURE_DIM
            features_list[hour][dim] = value

    return {
        "ip_port": relay["ip_port"],
        "features": features_list
    }


def main():
    global GROUP_DIRS


    os.makedirs(OUTPUT_BASE_PATH, exist_ok=True)


    GROUP_DIRS = {
        "group1": get_group_bandwidth_dirs("group1"),
        "group2": get_group_bandwidth_dirs("group2"),
        "group3": get_group_bandwidth_dirs("group3")
    }
    print(f"分组文件夹统计：group1={len(GROUP_DIRS['group1'])}, "
          f"group2={len(GROUP_DIRS['group2'])}, group3={len(GROUP_DIRS['group3'])}")


    us_data = load_us_institution_mapping()
    all_relays = get_all_relays_info()

    if not all_relays:
        print("未找到任何中继，退出")
        return


    relay_groups = {
        "group1": [], "group2": [], "group3": [], "group4": []
    }
    for relay in all_relays:
        relay_groups[relay["group"]].append(relay)

    print(f"中继分组统计：group1={len(relay_groups['group1'])}, "
          f"group2={len(relay_groups['group2'])}, "
          f"group3={len(relay_groups['group3'])}, "
          f"group4={len(relay_groups['group4'])}")


    processed_ips = get_processed_ips()
    last_processed_index = load_processing_state()
    print(f"上次处理到索引: {last_processed_index}，已处理中继数: {len(processed_ips)}")


    current_batch = []
    batch_number = 0

    for stage in ["group1", "group2", "group3", "group4"]:
        print(f"\n===== 开始处理 {stage} 中继 =====")
        current_relays = [
            r for r in relay_groups[stage]
            if r["ip_port"] not in processed_ips
            and r["id"] > last_processed_index
        ]

        if not current_relays:
            print(f"{stage} 无未处理中继，跳过")
            continue


        for relay in current_relays:
            print(f"\n===== 处理 {stage} 中继 {relay['id'] + 1}/{len(all_relays)}: {relay['ip_port']} =====")
            try:

                relevant_files = collect_relevant_files(relay, current_group=stage if stage != "group4" else None)


                relay_result = process_single_relay(relay, us_data, relevant_files)
                current_batch.append(relay_result)
                processed_ips.add(relay["ip_port"])
                save_processing_state(relay["id"])
            except Exception as e:
                print(f"处理中继 {relay['ip_port']} 失败：{str(e)}")
                continue


            if len(current_batch) >= BATCH_SIZE:
                batch_file = os.path.join(OUTPUT_BASE_PATH, f"relays_features_batch_{batch_number}.json")
                with open(batch_file, 'w', encoding='utf-8') as f:
                    json.dump(current_batch, f, ensure_ascii=False, indent=2)
                print(f"===== 批次 {batch_number} 保存完成（{len(current_batch)} 个中继）=====")
                print(f"文件路径: {batch_file}")

                current_batch = []
                batch_number += 1


        read_bandwidth_file.cache_clear()
        print(f"===== {stage} 处理完成，已释放文件缓存 =====")


    if current_batch:
        batch_file = os.path.join(OUTPUT_BASE_PATH, f"relays_features_batch_{batch_number}.json")
        with open(batch_file, 'w', encoding='utf-8') as f:
            json.dump(current_batch, f, ensure_ascii=False, indent=2)
        print(f"===== 最后批次 {batch_number} 保存完成（{len(current_batch)} 个中继）=====")
        print(f"文件路径: {batch_file}")

    print("\n===== 所有中继处理完成 =====")
    print(f"总处理中继数: {len(processed_ips)}")
    print(f"批次文件保存至: {OUTPUT_BASE_PATH}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
