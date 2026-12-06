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

def normalize_to_underscore(ip_port):

    if isinstance(ip_port, str) and ':' in ip_port:
        return ip_port.replace(':', '_')
    return ip_port

def load_malicious_relays(malicious_file_path):

    malicious_set = set()

    try:

        with open(malicious_file_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line_num, line in enumerate(f, 1):
                line_stripped = line.strip()


                if not line_stripped or line_stripped.startswith('#'):
                    continue


                parts = line_stripped.split('\t')
                if len(parts) < 1:
                    print(f"⚠️  警告：恶意列表第{line_num}行格式错误（无有效字段），跳过 → 原行：{line_stripped}")
                    continue

                malicious_ip_port = parts[0].strip()


                if '_' not in malicious_ip_port:
                    print(f"⚠️  警告：恶意列表第{line_num}行格式错误（无下划线），跳过 → IP_端口：{malicious_ip_port}")
                    continue
                ip_part, port_part = malicious_ip_port.split('_', 1)
                if not ip_part or not port_part.isdigit():
                    print(f"⚠️  警告：恶意列表第{line_num}行格式错误（IP或端口无效），跳过 → IP_端口：{malicious_ip_port}")
                    continue


                malicious_set.add(malicious_ip_port)

        print(f"✅ 成功加载恶意中继列表：共 {len(malicious_set)} 个恶意中继")
        return malicious_set

    except FileNotFoundError:
        print(f"❌ 错误：恶意中继列表文件不存在 → 路径：{malicious_file_path}")
        raise
    except PermissionError:
        print(f"❌ 错误：无权限读取恶意中继列表 → 路径：{malicious_file_path}")
        raise
    except Exception as e:
        print(f"❌ 错误：加载恶意中继列表失败 → 原因：{str(e)}")
        raise

def process_single_feature_file(file_path, malicious_set):

    try:

        file_name = os.path.basename(file_path)
        with open(file_path, 'r', encoding='utf-8') as f:
            relay_features = json.load(f)

        if not isinstance(relay_features, list):
            return (False, f"文件 {file_name} 格式错误（非JSON数组），跳过")
        if len(relay_features) == 0:
            return (True, f"文件 {file_name} 为空（无中继数据），跳过")


        malicious_count = 0
        normal_count = 0
        invalid_count = 0

        for relay in relay_features:

            if 'ip_port' not in relay or not isinstance(relay['ip_port'], str):
                invalid_count += 1
                continue


            normalized_ip = normalize_to_underscore(relay['ip_port'])
            if normalized_ip in malicious_set:
                relay['label'] = 1
                malicious_count += 1
            else:
                relay['label'] = 0
                normal_count += 1


        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(relay_features, f, ensure_ascii=False, indent=2)


        total_valid = malicious_count + normal_count
        result_msg = (
            f"文件 {file_name} 处理完成 → "
            f"有效中继：{total_valid} 个（恶意：{malicious_count} 个，正常：{normal_count} 个），"
            f"无效条目：{invalid_count} 个（缺少ip_port）"
        )
        return (True, result_msg)

    except json.JSONDecodeError:
        return (False, f"文件 {os.path.basename(file_path)} 解析失败（非合法JSON），跳过")
    except PermissionError:
        return (False, f"文件 {os.path.basename(file_path)} 无写入权限，跳过")
    except Exception as e:
        return (False, f"文件 {os.path.basename(file_path)} 处理失败 → 原因：{str(e)}")

def batch_process_feature_files(feature_dir, malicious_set, num_workers=None):


    feature_file_pattern = os.path.join(feature_dir, 'merged_features_*.json')
    feature_files = glob.glob(feature_file_pattern)

    if not feature_files:
        print(f"❌ 错误：在特征目录中未找到符合条件的文件 → 目录：{feature_dir}，格式：merged_features_*.json")
        return


    def extract_file_number(file_path):
        match = re.search(r'merged_features_(\d+)\.json', file_path)
        return int(match.group(1)) if match else -1

    feature_files_sorted = sorted(feature_files, key=extract_file_number)
    total_files = len(feature_files_sorted)
    print(f"\n✅ 找到特征文件：共 {total_files} 个（已按编号排序）")


    if num_workers is None:
        cpu_count = mp.cpu_count()
        num_workers = min(max(1, int(cpu_count * 0.8)), total_files)
    num_workers = max(1, min(num_workers, total_files))
    print(f"🔧 并行配置：使用 {num_workers} 个进程处理 {total_files} 个文件")


    process_func = partial(process_single_feature_file, malicious_set=malicious_set)

    print("\n🚀 开始批量处理特征文件...")
    with mp.Pool(processes=num_workers) as pool:

        results = list(tqdm(
            pool.imap(process_func, feature_files_sorted),
            total=total_files,
            desc="全局处理进度",
            unit="文件",
            ncols=100
        ))


    total_success = 0
    total_failed = 0
    global_malicious = 0
    global_normal = 0
    global_invalid = 0
    failed_messages = []

    for success, msg in results:
        if success:
            total_success += 1

            count_match = re.search(
                r'恶意：(\d+) 个，正常：(\d+) 个.*无效条目：(\d+) 个',
                msg
            )
            if count_match:
                global_malicious += int(count_match.group(1))
                global_normal += int(count_match.group(2))
                global_invalid += int(count_match.group(3))
        else:
            total_failed += 1
            failed_messages.append(msg)


    print(f"\n=== 批量处理完成 ====")
    print(f"文件处理结果：成功 {total_success} 个 / 失败 {total_failed} 个（总计 {total_files} 个）")
    print(f"中继标签统计：恶意 {global_malicious} 个 / 正常 {global_normal} 个（有效中继 {global_malicious + global_normal} 个）")
    print(f"无效条目统计：共 {global_invalid} 个（缺少ip_port字段）")


    if failed_messages:
        print(f"\n⚠️  失败文件详情（共 {len(failed_messages)} 个，显示前10个）：")
        for i, msg in enumerate(failed_messages[:10], 1):
            print(f"  {i}. {msg}")
        if len(failed_messages) > 10:
            print(f"  ... 还有 {len(failed_messages) - 10} 个失败文件未显示")

def main():


    MALICIOUS_FILE_PATH = ""

    FEATURE_DIR = ""

    MANUAL_WORKERS = None


    print("=" * 60)
    print("          中继特征文件 label 标签添加工具          ")
    print("=" * 60)


    print("\n【步骤1/2】加载恶意中继列表...")
    try:
        malicious_relays = load_malicious_relays(MALICIOUS_FILE_PATH)
    except Exception:
        print("\n❌ 加载恶意列表失败，程序终止")
        return


    print("\n【步骤2/2】批量处理特征文件...")
    batch_process_feature_files(FEATURE_DIR, malicious_relays, MANUAL_WORKERS)

    print(f"\n" + "=" * 60)
    print(f"任务完成！所有特征文件已更新，新增 label 属性：")
    print(f"  - label=1：恶意中继（来自 {os.path.basename(MALICIOUS_FILE_PATH)}）")
    print(f"  - label=0：正常中继（不在恶意列表中）")
    print(f"  - 结果路径：{FEATURE_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()
