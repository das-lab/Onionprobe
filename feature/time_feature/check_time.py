import os
import re
from datetime import datetime, timedelta
from collections import defaultdict
from tqdm import tqdm


def parse_time(time_str):

    return datetime.strptime(time_str, "%Y-%m-%d-%H-%M-%S")

def parse_time_with_space(time_str):

    return datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S")

def time_to_str(dt):

    return dt.strftime("%Y-%m-%d-%H-%M-%S")

def time_to_str_space(dt):

    return dt.strftime("%Y-%m-%d %H:%M:%S")

def read_fingerprint_groups(file_path):

    relay_fingerprints = defaultdict(list)
    pattern = r'([A-F0-9]+)\((\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\)'

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="读取指纹文件分组"):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('\t')
            if len(parts) != 2:
                continue
            ip_port, fp_info = parts


            matches = re.findall(pattern, fp_info)
            if matches:
                for fp, start_str, end_str in matches:
                    try:
                        start_dt = parse_time_with_space(start_str)
                        end_dt = parse_time_with_space(end_str)
                        relay_fingerprints[ip_port].append((fp, start_dt, end_dt))
                    except:
                        continue
            else:

                fp = fp_info.strip()
                start_dt = datetime.min
                end_dt = datetime.max
                relay_fingerprints[ip_port].append((fp, start_dt, end_dt))


    for ip_port in relay_fingerprints:

        relay_fingerprints[ip_port].sort(key=lambda x: x[2])


    fingerprint_groups = defaultdict(list)
    for ip_port, fp_list in relay_fingerprints.items():

        latest_fp = fp_list[-1][0] if fp_list else None
        if latest_fp and ip_port not in fingerprint_groups[latest_fp]:
            fingerprint_groups[latest_fp].append(ip_port)


    valid_groups = {
        fp: ips for fp, ips in fingerprint_groups.items()
        if len(ips) >= 2
    }
    print(f"按指纹分组完成，共得到 {len(valid_groups)} 个有效组（每组至少2个中继）")
    return valid_groups, relay_fingerprints

def get_valid_fingerprint(fp_list, dt):


    for fp, start_dt, end_dt in fp_list:
        if start_dt <= dt <= end_dt:
            return fp


    candidate_fps = [(fp, end_dt) for fp, _, end_dt in fp_list if end_dt <= dt]
    if candidate_fps:

        candidate_fps.sort(key=lambda x: x[1], reverse=True)
        return candidate_fps[0][0]


    return fp_list[-1][0]

def read_online_sequences(file_path):

    sequences = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="读取在线序列"):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('\t')
            if len(parts) != 2:
                continue
            ip_port, seq_str = parts
            try:
                seq = eval(seq_str)
                if isinstance(seq, list) and all(isinstance(x, int) for x in seq):
                    sequences[ip_port] = seq
            except:
                continue
    return sequences

def read_last_online(file_path):

    last_online = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) == 2:
                ip_port, time_str = parts
                try:
                    last_online[ip_port] = parse_time(time_str)
                except:
                    continue
    return last_online

def get_time_index_map(last_online_time, seq_length):

    time_map = {}
    for idx in range(seq_length):
        hours_before = (seq_length - 1) - idx
        dt = last_online_time - timedelta(hours=hours_before)
        time_map[dt] = idx
    return time_map

def find_partial_common_online_times(relay_list, online_sequences, last_online_data):


    valid_relays = [
        ip for ip in relay_list
        if ip in online_sequences and ip in last_online_data
    ]
    if len(valid_relays) < 2:
        return {}


    relay_time_status = {}
    all_times = set()

    for ip in valid_relays:
        seq = online_sequences[ip]
        last_time = last_online_data[ip]
        time_map = get_time_index_map(last_time, len(seq))


        time_status = {}
        for dt, idx in time_map.items():
            time_status[dt] = (seq[idx] == 1)
            all_times.add(dt)

        relay_time_status[ip] = time_status


    time_online_relays = defaultdict(list)
    for dt in all_times:
        online_ips = []
        for ip in valid_relays:

            if dt in relay_time_status[ip] and relay_time_status[ip][dt]:
                online_ips.append(ip)


        if len(online_ips) >= 2:
            time_online_relays[dt] = online_ips

    return time_online_relays

def verify_fingerprint_for_online_relays(online_ips, dt, relay_fingerprints):

    fingerprints = []
    for ip in online_ips:

        fp_list = relay_fingerprints.get(ip, [])
        valid_fp = get_valid_fingerprint(fp_list, dt)
        fingerprints.append(valid_fp)


    if all(fp == fingerprints[0] for fp in fingerprints):
        return True, fingerprints[0]
    return False, None

def main():

    fingerprint_file = ""
    online_seq_file = ""
    last_online_file = ""
    output_file = ""


    print("===== 步骤1：按相同指纹分组 =====")
    fingerprint_groups, relay_fingerprints = read_fingerprint_groups(fingerprint_file)
    if not fingerprint_groups:
        print("未找到符合条件的指纹组，程序退出")
        return


    print("\n===== 步骤2：读取在线状态数据 =====")
    online_sequences = read_online_sequences(online_seq_file)
    last_online_data = read_last_online(last_online_file)
    print(f"成功读取 {len(online_sequences)} 条在线序列，{len(last_online_data)} 条最后在线时间")


    print("\n===== 步骤3：检查部分中继共同在线时间并验证指纹 =====")
    result_groups = []

    for fp, relay_list in tqdm(fingerprint_groups.items(), desc="处理指纹组"):

        time_online_relays = find_partial_common_online_times(relay_list, online_sequences, last_online_data)
        if not time_online_relays:
            continue


        valid_time_details = []
        for dt, online_ips in time_online_relays.items():
            is_consistent, fp_value = verify_fingerprint_for_online_relays(online_ips, dt, relay_fingerprints)
            if is_consistent:
                valid_time_details.append({
                    "time": time_to_str(dt),
                    "online_relays": online_ips,
                    "fingerprint": fp_value
                })

        if valid_time_details:

            all_online_pairs = set()
            for detail in valid_time_details:
                ips = detail["online_relays"]

                for i in range(len(ips)):
                    for j in range(i+1, len(ips)):
                        pair = tuple(sorted([ips[i], ips[j]]))
                        all_online_pairs.add(pair)


            result_groups.append({
                "fingerprint": fp,
                "total_relays": relay_list,
                "valid_time_count": len(valid_time_details),
                "valid_time_details": valid_time_details,
                "online_relay_pairs": list(all_online_pairs),
                "pair_count": len(all_online_pairs)
            })


    print(f"\n===== 步骤4：输出结果 =====")
    print(f"共找到 {len(result_groups)} 个符合条件的中继组（相同指纹+至少2个中继同时在线+该时间点指纹一致）")

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("# 符合条件的中继组：相同指纹+至少2个中继同时在线+该时间点指纹一致\n")
        f.write("# 格式：组ID\t指纹\t组内总中继数\t有效时间点数量\t中继对数量\t示例时间点及在线中继\n\n")

        for i, group in enumerate(result_groups, 1):

            print(f"\n===== 组 {i} =====")
            print(f"指纹：{group['fingerprint']}")
            print(f"组内总中继：{len(group['total_relays'])} 个")
            print(f"有效时间点数量：{group['valid_time_count']}")
            print(f"符合条件的中继对数量：{group['pair_count']}")
            print(f"示例时间点1：{group['valid_time_details'][0]['time']}，在线中继：{group['valid_time_details'][0]['online_relays']}")


            f.write(f"{i}\t")
            f.write(f"{group['fingerprint']}\t")
            f.write(f"{len(group['total_relays'])}\t")
            f.write(f"{group['valid_time_count']}\t")
            f.write(f"{group['pair_count']}\t")

            first_detail = group['valid_time_details'][0]
            f.write(f"{first_detail['time']}:{','.join(first_detail['online_relays'])}...\n")

    print(f"\n结果已保存至：{output_file}")

if __name__ == "__main__":
    main()
