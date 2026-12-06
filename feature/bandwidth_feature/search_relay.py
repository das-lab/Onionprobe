import os
from tqdm import tqdm


TARGET_STRING = "1.1.162.88 9001"
SEARCH_DIR = ""


def find_string_in_files():

    print(f"开始在 {SEARCH_DIR} 中查找字符串：{TARGET_STRING}")


    all_files = []
    for root, dirs, files in os.walk(SEARCH_DIR):
        for file in files:

            if "consensus" in file.lower() or "bandwidth" in file.lower():
                all_files.append(os.path.join(root, file))

    print(f"共发现 {len(all_files)} 个待检查文件，开始查找...")


    for file_path in tqdm(all_files, desc="查找文件", unit="个"):
        try:

            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

                if TARGET_STRING in content:
                    print(f"\n===== 找到匹配文件 =====")
                    print(f"文件路径：{file_path}")
                    print(f"包含字符串：{TARGET_STRING}")
                    return
        except Exception as e:

            continue


    print(f"\n未在 {SEARCH_DIR} 目录下的任何文件中找到字符串：{TARGET_STRING}")


if __name__ == "__main__":
    find_string_in_files()
