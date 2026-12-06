import os
import re
import argparse
from datetime import datetime

def parse_date(date_string):

    return datetime.strptime(date_string, '%Y-%m-%d')

def parse_datetime(datetime_string):

    return datetime.strptime(datetime_string, '%Y-%m-%d-%H-%M-%S')

def parse_relay_section(section):

    section = section.strip()
    if not section:
        return None


    relay_match = re.search(r'中继: (.*?)\n', section)
    if not relay_match:
        return None
    ip_port = relay_match.group(1).strip()


    fp_time_ranges = []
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


                fp_time_ranges.append((start, end))
            except:
                continue

    return {
        "ip_port": ip_port,
        "fp_time_ranges": fp_time_ranges,
        "raw_section": section
    }

def classify_group(relay_info, time_groups):


    if not relay_info["fp_time_ranges"]:
        return "group4"


    groups = set()
    for (start, end) in relay_info["fp_time_ranges"]:
        for group_name, time_range in time_groups.items():

            if not (end < time_range["start"] or start > time_range["end"]):
                groups.add(group_name)


    if len(groups) == 1:
        return groups.pop()
    else:
        return "group4"

def main():
    parser = argparse.ArgumentParser(description="将中继指纹映射文件按时间分组")
    parser.add_argument("--input_file", type=str, required=True,
                        help="输入文件路径 (relay_time_fingerprint_mapping_*.txt)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="输出目录路径")
    parser.add_argument("--group1_file", type=str, required=True,
                        help="第一组输出文件名")
    parser.add_argument("--group2_file", type=str, required=True,
                        help="第二组输出文件名")
    parser.add_argument("--group3_file", type=str, required=True,
                        help="第三组输出文件名")
    parser.add_argument("--group4_file", type=str, required=True,
                        help="第四组输出文件名")
    parser.add_argument("--group1_start", type=parse_date, required=True,
                        help="第一组开始日期，格式: YYYY-MM-DD")
    parser.add_argument("--group1_end", type=parse_datetime, required=True,
                        help="第一组结束日期时间，格式: YYYY-MM-DD-HH-MM-SS")
    parser.add_argument("--group2_start", type=parse_date, required=True,
                        help="第二组开始日期，格式: YYYY-MM-DD")
    parser.add_argument("--group2_end", type=parse_datetime, required=True,
                        help="第二组结束日期时间，格式: YYYY-MM-DD-HH-MM-SS")
    parser.add_argument("--group3_start", type=parse_date, required=True,
                        help="第三组开始日期，格式: YYYY-MM-DD")
    parser.add_argument("--group3_end", type=parse_datetime, required=True,
                        help="第三组结束日期时间，格式: YYYY-MM-DD-HH-MM-SS")
    parser.add_argument("--separator", type=str, default="-" * 100,
                        help="中继信息分隔符，默认: '-' * 100")

    args = parser.parse_args()


    TIME_GROUPS = {
        "group1": {
            "start": args.group1_start,
            "end": args.group1_end
        },
        "group2": {
            "start": args.group2_start,
            "end": args.group2_end
        },
        "group3": {
            "start": args.group3_start,
            "end": args.group3_end
        }
    }


    os.makedirs(args.output_dir, exist_ok=True)


    group_files = {
        "group1": open(os.path.join(args.output_dir, args.group1_file), "w", encoding="utf-8"),
        "group2": open(os.path.join(args.output_dir, args.group2_file), "w", encoding="utf-8"),
        "group3": open(os.path.join(args.output_dir, args.group3_file), "w", encoding="utf-8"),
        "group4": open(os.path.join(args.output_dir, args.group4_file), "w", encoding="utf-8")
    }

    try:

        with open(args.input_file, "r", encoding="utf-8") as f:
            content = f.read()


        sections = re.split(re.escape(args.separator), content)
        total = len(sections)
        group_count = {"group1": 0, "group2": 0, "group3": 0, "group4": 0}


        for i, section in enumerate(sections, 1):

            if i % 1000 == 0:
                print(f"处理进度: {i}/{total} 中继，当前分组统计: {group_count}")


            relay_info = parse_relay_section(section)
            if not relay_info:
                continue


            group = classify_group(relay_info, TIME_GROUPS)
            group_count[group] += 1


            group_files[group].write(relay_info["raw_section"] + "\n" + args.separator + "\n")

        print("\n处理完成，最终分组统计:")
        for group, count in group_count.items():
            print(f"{group}: {count} 个中继")

    finally:

        for f in group_files.values():
            f.close()
        print("\n所有文件已保存至:", args.output_dir)

if __name__ == "__main__":
    main()
