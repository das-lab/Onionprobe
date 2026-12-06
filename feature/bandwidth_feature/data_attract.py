import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import os
import json
from tqdm import tqdm
from joblib import Parallel, delayed
import multiprocessing

def process_features(original_features):

    processed = []
    for row in original_features:
        processed_row = []

        for i in range(6):
            group = row[i*7 : (i+1)*7]
            if len(group) != 7:
                continue

            processed_row.append(group[1])

            processed_row.append(min(group[3], group[4], group[5]))

            processed_row.append(group[6])
        if len(processed_row) == 18:
            processed.append(processed_row)
    return processed

def process_single_file(file_path):

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        processed = []
        for relay in data:

            processed_relay = {
                "ip_port": relay.get("ip_port", ""),
                "features": process_features(relay.get("features", []))
            }
            processed.append(processed_relay)
        return processed

    except Exception as e:
        print(f"处理文件 {os.path.basename(file_path)} 时出错: {str(e)}")
        return []

def main():

    input_dir = ""
    output_dir = ""
    batch_size = 1000
    max_workers = multiprocessing.cpu_count()


    os.makedirs(output_dir, exist_ok=True)


    input_files = [
        os.path.join(input_dir, f"relays_features_batch_{i}.json")
        for i in range(128)
    ]

    valid_files = [f for f in input_files if os.path.exists(f)]
    print(f"发现 {len(valid_files)} 个有效文件（共128个）")


    print(f"使用 {max_workers} 个CPU核心并行处理...")
    results = Parallel(
        n_jobs=max_workers,
        verbose=10,
        batch_size=1
    )(delayed(process_single_file)(file) for file in valid_files)


    all_relays = []
    for res in results:
        all_relays.extend(res)
    print(f"共处理 {len(all_relays)} 个中继")


    output_counter = 0
    for i in range(0, len(all_relays), batch_size):
        batch = all_relays[i:i+batch_size]
        output_file = os.path.join(output_dir, f"processed_relays_{output_counter}.json")
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(batch, f, ensure_ascii=False, indent=2)
            output_counter += 1
        except Exception as e:
            print(f"保存文件 {output_file} 时出错: {str(e)}")

    print(f"处理完成！生成 {output_counter} 个输出文件")

if __name__ == "__main__":
    main()
