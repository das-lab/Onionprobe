import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import os
import re
from collections import defaultdict

def extract_date_from_path(file_path):

    date_pattern = r'\d{4}-\d{2}-\d{2}'
    match = re.search(date_pattern, file_path)
    if match:
        return match.group()
    return None

def main():

    input_file = ""

    output_dir = ""
    os.makedirs(output_dir, exist_ok=True)


    month_data = defaultdict(list)

    total_count = 0
    success_count = 0
    failed_records = []

    print(f"开始处理文件: {input_file}")

    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            total_count += 1

            parts = line.split('\t')
            if len(parts) != 3:
                failed_records.append(f"行 {line_num}: 格式不正确，分割后得到 {len(parts)} 部分")
                continue

            ip_port, first_occurrence_path, _ = parts


            date_str = extract_date_from_path(first_occurrence_path)
            if not date_str:
                failed_records.append(f"行 {line_num}: 无法从路径中提取日期 - {first_occurrence_path}")
                continue


            try:
                year_month = date_str[:7]

                if (year_month < "2022-01" or year_month > "2025-06"):
                    failed_records.append(f"行 {line_num}: 日期不在2022-2024范围内 - {year_month}")
                    continue

                month_data[year_month].append(ip_port)
                success_count += 1
            except Exception as e:
                failed_records.append(f"行 {line_num}: 日期处理错误 - {str(e)}")
                continue


    for year_month, ip_ports in month_data.items():
        output_file = os.path.join(output_dir, f"relays_first_occurrence_{year_month}.txt")
        with open(output_file, 'w', encoding='utf-8') as f:

            for ip_port in ip_ports:
                f.write(f"{ip_port}\n")
        print(f"已生成 {year_month} 的文件，包含 {len(ip_ports)} 个中继")


    print(f"\n处理完成，总记录数: {total_count}")
    print(f"成功处理: {success_count}")
    print(f"生成文件数: {len(month_data)}")


    if failed_records:
        error_file = os.path.join(output_dir, "processing_errors.txt")
        with open(error_file, 'w', encoding='utf-8') as f:
            for err in failed_records:
                f.write(f"{err}\n")
        print(f"注意：有 {len(failed_records)} 条记录处理失败，详情见 {error_file}")

if __name__ == "__main__":
    main()
