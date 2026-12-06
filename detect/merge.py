import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

import os
import json
import glob
import re
import multiprocessing as mp
from functools import partial
from tqdm import tqdm


mp.set_start_method('fork', force=True)

def normalize_ip_port(ip_port):

    if '_' in ip_port:
        return ip_port.replace('_', ':')
    return ip_port

def load_set_features(set_feature_path):

    try:
        with open(set_feature_path, 'r', encoding='utf-8') as f:
            set_features = json.load(f)

        set_feature_map = {}
        for item in set_features:
            normalized_ip = normalize_ip_port(item['ip_port'])
            set_feature_map[normalized_ip] = item['feature']

        print(f"成功加载 {len(set_feature_map)} 个配置特征")

        sample_ips = list(set_feature_map.keys())[:5]
        print(f"配置特征中的样例IP: {sample_ips}")
        return set_feature_map
    except Exception as e:
        print(f"加载配置特征失败: {str(e)}")
        return {}

def load_time_features(time_feature_path):

    try:
        with open(time_feature_path, 'r', encoding='utf-8') as f:
            time_features = json.load(f)

        time_feature_map = {}
        for ip_port, data in time_features.items():
            normalized_ip = normalize_ip_port(ip_port)
            time_feature_map[normalized_ip] = data['time_feature']

        print(f"成功加载 {len(time_feature_map)} 个时序特征")

        sample_ips = list(time_feature_map.keys())[:5]
        print(f"时序特征中的样例IP: {sample_ips}")
        return time_feature_map
    except Exception as e:
        print(f"加载时序特征失败: {str(e)}")
        return {}

def process_single_file(file_path, set_feature_map, time_feature_map, output_dir):

    try:

        with open(file_path, 'r', encoding='utf-8') as f:
            bandwidth_data = json.load(f)

        merged_data = []
        missing_set_features = 0
        missing_time_features = 0

        for item in bandwidth_data:

            normalized_ip = normalize_ip_port(item['ip_port'])


            set_feature = set_feature_map.get(normalized_ip, [])
            time_feature = time_feature_map.get(normalized_ip, [])

            if not set_feature:
                missing_set_features += 1
            if not time_feature:
                missing_time_features += 1


            merged_item = {
                'ip_port': normalized_ip,
                'set_feature': set_feature,
                'time_feature': time_feature,
                'bandwidth_feature': item.get('features', [])
            }

            merged_data.append(merged_item)


        print(f"文件 {file_path} 处理完成: {len(bandwidth_data)} 个条目, "
              f"其中 {missing_set_features} 个缺少set_feature, "
              f"{missing_time_features} 个缺少time_feature")


        file_num = re.search(r'processed_relays_(\d+)\.json', file_path).group(1)
        output_file = os.path.join(output_dir, f'merged_features_{file_num}.json')


        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(merged_data, f, ensure_ascii=False, indent=2)

        return (True, file_path, missing_set_features, missing_time_features)
    except Exception as e:
        return (False, f"处理文件 {file_path} 失败: {str(e)}", 0, 0)

def process_bandwidth_files(bandwidth_dir, set_feature_map, time_feature_map, output_dir, num_workers=None):


    os.makedirs(output_dir, exist_ok=True)


    bandwidth_files = sorted(
        glob.glob(os.path.join(bandwidth_dir, 'processed_relays_*.json')),
        key=lambda x: int(re.search(r'processed_relays_(\d+)\.json', x).group(1))
    )

    if not bandwidth_files:
        print("未找到任何带宽特征文件")
        return


    if num_workers is None:
        num_workers = min(mp.cpu_count(), len(bandwidth_files))
    print(f"使用 {num_workers} 个进程并行处理 {len(bandwidth_files)} 个文件")


    if bandwidth_files:
        with open(bandwidth_files[0], 'r', encoding='utf-8') as f:
            sample_bandwidth_data = json.load(f)
        sample_ips = [normalize_ip_port(item['ip_port']) for item in sample_bandwidth_data[:5]]
        print(f"带宽特征中的样例IP: {sample_ips}")


    process_func = partial(
        process_single_file,
        set_feature_map=set_feature_map,
        time_feature_map=time_feature_map,
        output_dir=output_dir
    )


    with mp.Pool(processes=num_workers) as pool:

        results = list(tqdm(
            pool.imap(process_func, bandwidth_files),
            total=len(bandwidth_files),
            desc="处理特征文件"
        ))


    success_count = 0
    total_missing_set = 0
    total_missing_time = 0
    error_messages = []
    for result in results:
        if result[0]:
            success_count += 1
            total_missing_set += result[2]
            total_missing_time += result[3]
        else:
            error_messages.append(result[1])


    print(f"\n处理完成: {success_count}/{len(bandwidth_files)} 个文件成功")
    print(f"总计缺失 set_feature: {total_missing_set}")
    print(f"总计缺失 time_feature: {total_missing_time}")
    if error_messages:
        print(f"有 {len(error_messages)} 个文件处理失败:")
        for msg in error_messages[:5]:
            print(f"  - {msg}")
        if len(error_messages) > 5:
            print(f"  - 还有 {len(error_messages)-5} 个错误未显示")

    print(f"合并后的特征文件已保存至: {output_dir}")

def main():

    bandwidth_dir = ""
    set_feature_path = ""
    time_feature_path = ""
    output_dir = ""


    set_feature_map = load_set_features(set_feature_path)
    if not set_feature_map:
        print("没有加载到配置特征，程序退出")
        return


    time_feature_map = load_time_features(time_feature_path)
    if not time_feature_map:
        print("没有加载到时序特征，程序退出")
        return


    process_bandwidth_files(bandwidth_dir, set_feature_map, time_feature_map, output_dir)

if __name__ == "__main__":
    main()
