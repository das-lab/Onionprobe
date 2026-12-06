import os
import re
import argparse
import multiprocessing
from tqdm import tqdm
from multiprocessing import Manager, Pool

def load_target_relays(relays_path):

    target_relays = set()
    try:
        with open(relays_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if line:
                    normalized = line.replace(':', '_')
                    target_relays.add(normalized)
        print(f"成功加载 {len(target_relays)} 个目标中继")
        return target_relays
    except Exception as e:
        print(f"加载中继列表失败: {str(e)}")
        return set()

def generate_descriptor_paths(root_dir, start_year, start_month, end_year, end_month):

    paths = []
    subdirs = [f"{c}" for c in '0123456789abcdef']


    year_month_list = []
    current_year, current_month = start_year, start_month
    while (current_year < end_year) or (current_year == end_year and current_month <= end_month):
        year_month_list.append((current_year, current_month))
        current_month += 1
        if current_month > 12:
            current_month = 1
            current_year += 1

    print(f"开始扫描描述符文件（{start_year}-{start_month:02d} 到 {end_year}-{end_month:02d}）...")
    print(f"共需处理 {len(year_month_list)} 个月份文件夹...")
    month_pbar = tqdm(year_month_list, desc="月份文件夹处理进度")

    for year, month in month_pbar:
        month_str = f"{year}-{month:02d}"
        month_dir = os.path.join(root_dir, f"server-descriptors-{month_str}")

        if not os.path.exists(month_dir):
            month_pbar.set_postfix_str(f"跳过不存在的月份: {month_str}")
            continue


        subdir_count = 0
        total_subdirs = len(subdirs) * len(subdirs)
        for sub1 in subdirs:
            sub1_path = os.path.join(month_dir, sub1)

            try:
                with os.scandir(sub1_path) as entries:
                    if not any(entry.is_dir() for entry in entries):
                        continue
            except (FileNotFoundError, PermissionError):
                continue

            for sub2 in subdirs:
                sub2_path = os.path.join(sub1_path, sub2)
                try:

                    with os.scandir(sub2_path) as entries:
                        for entry in entries:
                            if entry.is_file():
                                paths.append(entry.path)
                except (FileNotFoundError, PermissionError):
                    continue

                subdir_count += 1

                month_pbar.set_postfix_str(
                    f"{month_str} - 子目录处理: {subdir_count}/{total_subdirs}，已收集文件: {len(paths)}"
                )

    month_pbar.close()
    print(f"扫描完成，共找到 {len(paths)} 个描述符文件")
    return paths

def parse_descriptor(file_path, target_relays):

    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()


            router_match = re.search(
                r'^router\s+\S+\s+(\d+\.\d+\.\d+\.\d+)\s+(\d+)\s',
                content,
                re.MULTILINE
            )


            fp_match = re.search(
                r'^fingerprint\s+(.+)$',
                content,
                re.MULTILINE
            )


            published_match = re.search(
                r'^published\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})$',
                content,
                re.MULTILINE
            )

            if not (router_match and fp_match and published_match):
                return None

            ip = router_match.group(1)
            port = router_match.group(2)
            relay_id = f"{ip}_{port}"

            if relay_id in target_relays:
                fingerprint = fp_match.group(1).replace(' ', '')
                published_date = published_match.group(1)
                return (relay_id, fingerprint, published_date)
            return None

    except Exception as e:
        return None

def process_files_batch(args):

    file_batch, target_relays, progress_queue = args
    results = {}

    for file_path in file_batch:
        result = parse_descriptor(file_path, target_relays)
        if result:
            relay_id, fp, date = result
            if relay_id not in results:
                results[relay_id] = {}
            if fp not in results[relay_id]:
                results[relay_id][fp] = set()
            results[relay_id][fp].add(date)
        progress_queue.put(1)

    return results

def load_existing_results(output_path):

    existing_relays = set()
    if os.path.exists(output_path):
        try:
            with open(output_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split('\t')
                        if len(parts) >= 1:
                            existing_relays.add(parts[0])
            print(f"已存在结果文件，包含 {len(existing_relays)} 个中继的信息")
        except Exception as e:
            print(f"读取已存在结果文件失败: {str(e)}")
    else:
        print("结果文件不存在，将创建新文件")
    return existing_relays

def main():
    parser = argparse.ArgumentParser(description="提取中继指纹信息")
    parser.add_argument("--relays_path", type=str, required=True, help="目标中继列表文件路径")
    parser.add_argument("--dataset_root", type=str, required=True, help="数据集根目录路径")
    parser.add_argument("--output_path", type=str, required=True, help="输出文件路径")

    args = parser.parse_args()


    import re
    filename = os.path.basename(args.relays_path)
    match = re.search(r'(\d{4})_(\d{1,2})_relays\.txt$', filename)
    if not match:
        print(f"错误: 无法从文件名 {filename} 推断年月信息")
        print("文件名应符合格式: *_YYYY_M_relays.txt 或 *_YYYY_MM_relays.txt")
        return

    year, month = int(match.group(1)), int(match.group(2))


    if year < 2000 or year > 2030:
        print("错误: 推断的年份必须在2000-2030之间")
        return

    if not (1 <= month <= 12):
        print("错误: 推断的月份必须在1-12之间")
        return


    target_relays = load_target_relays(args.relays_path)
    if not target_relays:
        print("无目标中继可处理，程序退出")
        return


    existing_relays = load_existing_results(args.output_path)


    target_relays_filtered = target_relays - existing_relays
    if not target_relays_filtered:
        print("所有目标中继都已存在于结果文件中，无需进一步处理")
        return

    print(f"需要处理 {len(target_relays_filtered)} 个新中继（已过滤掉 {len(target_relays) - len(target_relays_filtered)} 个已存在的中继）")


    if month == 1:
        start_year, start_month = year - 1, 12
    else:
        start_year, start_month = year, month - 1

    end_year, end_month = year, month

    descriptor_paths = generate_descriptor_paths(
        args.dataset_root,
        start_year, start_month,
        end_year, end_month
    )
    if not descriptor_paths:
        print("未找到描述符文件，程序退出")
        return


    total_files = len(descriptor_paths)
    num_processes = min(multiprocessing.cpu_count(), 16)
    batch_size = max(10, total_files // num_processes)

    batches = [
        descriptor_paths[i:i+batch_size]
        for i in range(0, total_files, batch_size)
    ]

    manager = Manager()
    progress_queue = manager.Queue()
    process_args = [(batch, target_relays_filtered, progress_queue) for batch in batches]


    print(f"使用 {num_processes} 个进程处理 {total_files} 个文件...")
    with Pool(processes=num_processes) as pool, \
         tqdm(total=total_files, desc="文件解析进度") as pbar:

        results = pool.map_async(process_files_batch, process_args)

        processed = 0
        while processed < total_files:
            processed += progress_queue.get()
            pbar.update(1)

        batch_results = results.get()


    final_results = {}
    for batch_res in batch_results:
        for relay_id, fp_dates in batch_res.items():
            if relay_id not in final_results:
                final_results[relay_id] = {}
            for fp, dates in fp_dates.items():
                if fp not in final_results[relay_id]:
                    final_results[relay_id][fp] = set()
                final_results[relay_id][fp].update(dates)


    if final_results:
        try:

            output_dir = os.path.dirname(args.output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)


            with open(args.output_path, 'a', encoding='utf-8') as f:
                for relay_id in sorted(final_results.keys()):
                    fp_dict = final_results[relay_id]
                    fp_list = sorted(fp_dict.keys())
                    fp_info = []


                    for fp in fp_list:
                        dates = fp_dict[fp]
                        earliest = min(dates)
                        latest = max(dates)
                        fp_info.append(f"{fp}({earliest},{latest})")

                    f.write(f"{relay_id}\t{','.join(fp_info)}\n")

            print(f"处理完成！新增 {len(final_results)} 个中继的指纹信息已追加到 {args.output_path}")
        except Exception as e:
            print(f"保存结果失败: {str(e)}")
    else:
        print("未找到任何新的中继指纹信息")

if __name__ == "__main__":
    main()
