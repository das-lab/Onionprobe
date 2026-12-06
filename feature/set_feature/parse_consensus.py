import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


import os
import sys
import argparse
from pathlib import Path
from tqdm import tqdm


def extract_relays_with_times_for_month(year, month, full_output_file, simple_output_file):

    base_dir = Path("")


    relays = {}


    print(f"正在收集 {year} 年 {month:02d} 月的所有共识文件并按时间排序...")
    all_files = []


    month_dir_name = f"consensuses-{year}-{month:02d}"
    month_dir = base_dir / month_dir_name
    if not month_dir.exists() or not month_dir.is_dir():
        print(f"警告: 目录 {month_dir} 不存在或不是目录")

        Path(full_output_file).parent.mkdir(parents=True, exist_ok=True)
        Path(simple_output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(full_output_file, "w", encoding="utf-8") as f:
            pass
        with open(simple_output_file, "w", encoding="utf-8") as f:
            pass
        print(f"已创建空的输出文件: {full_output_file} 和 {simple_output_file}")
        return


    for day in sorted(month_dir.iterdir(), key=lambda x: x.name):
        if not day.is_dir():
            continue


        for file in sorted(day.iterdir(), key=lambda x: x.name):
            if file.is_file():
                all_files.append(file)

    total_files = len(all_files)
    print(f"共发现 {total_files} 个共识文件，按时间顺序处理...")


    for file in tqdm(all_files, desc="处理文件", unit="个"):
        try:
            with open(file, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("r "):
                        parts = line.split()
                        if len(parts) >= 7:
                            ip = parts[-3]
                            port = parts[-2]

                            if port.isdigit() and 1 <= int(port) <= 65535:
                                relay_id = f"{ip}_{port}"
                                file_path = str(file)


                                if relay_id not in relays:
                                    relays[relay_id] = {"first": file_path, "last": file_path}
                                else:
                                    relays[relay_id]["last"] = file_path
        except Exception as e:

            continue

    try:

        full_output_path = Path(full_output_file)
        simple_output_path = Path(simple_output_file)
        full_output_path.parent.mkdir(parents=True, exist_ok=True)
        simple_output_path.parent.mkdir(parents=True, exist_ok=True)


        with open(full_output_file, "w", encoding="utf-8") as f:

            for relay_id in sorted(relays.keys()):
                f.write(f"{relay_id}\t{relays[relay_id]['first']}\t{relays[relay_id]['last']}\n")


        with open(simple_output_file, "w", encoding="utf-8") as f:
            for relay_id in sorted(relays.keys()):
                f.write(f"{relay_id}\n")

        print(f"\n处理完成！")
        print(f"完整结果已保存到：{full_output_file}")
        print(f"简化结果已保存到：{simple_output_file}")
        print(f"共记录 {len(relays)} 个中继的首次和最后出现文件")

    except Exception as e:
        print(f"保存文件失败：{str(e)}")


def main():
    parser = argparse.ArgumentParser(description="提取Tor网络中继信息")
    parser.add_argument("--year", type=int, required=True, help="年份，例如：2025")
    parser.add_argument("--month", type=int, required=True, help="月份，例如：7")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录路径")

    args = parser.parse_args()


    if args.month < 1 or args.month > 12:
        print("错误: 月份必须在1-12之间")
        sys.exit(1)

    try:
        from tqdm import tqdm
    except ImportError:
        print("请先安装所需库：pip install tqdm")
        exit(1)

    print(f"处理 {args.year} 年 {args.month:02d} 月的数据...")


    full_output_file = os.path.join(args.output_dir, f"{args.year}_{args.month:02d}_first_last.txt")
    simple_output_file = os.path.join(args.output_dir, f"{args.year}_{args.month:02d}_relays.txt")


    extract_relays_with_times_for_month(args.year, args.month, full_output_file, simple_output_file)

    print(f"\n处理完成！输出文件保存在: {args.output_dir}")


if __name__ == "__main__":
    main()
