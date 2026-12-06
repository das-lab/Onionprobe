import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import os


input_file_path = ""

output_file_path = ""


try:

    with open(input_file_path, "r", encoding="utf-8") as in_f, \
         open(output_file_path, "w", encoding="utf-8") as out_f:


        for line_num, line in enumerate(in_f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                out_f.write(line + "\n")
                continue


            parts = line.split("\t", 1)
            if len(parts) != 2:
                print(f"警告：第{line_num}行格式异常，已跳过 -> {line}")
                continue
            ip_port, seq_str = parts


            try:

                seq_list = list(map(int, seq_str.strip("[]").split(",")))

                if len(seq_list) != 2160:
                    print(f"警告：第{line_num}行序列长度≠2160（实际{len(seq_list)}），已跳过 -> {ip_port}")
                    continue


                seq_last720 = seq_list[1440:]

                if len(seq_last720) != 720:
                    print(f"警告：第{line_num}行截取后长度≠720，已跳过 -> {ip_port}")
                    continue


                seq_last720_str = "[" + ",".join(map(str, seq_last720)) + "]"

                out_f.write(f"{ip_port}\t{seq_last720_str}\n")

            except Exception as e:
                print(f"警告：第{line_num}行序列解析失败，已跳过 -> {ip_port}，错误：{str(e)}")
                continue

    print(f"处理完成！截取后的数据已保存到：\n{output_file_path}")
    print(f"关键信息：原序列长度2160 → 截取后长度720（索引1440-2159）")

except FileNotFoundError:
    print(f"错误：原文件不存在，请检查路径 -> {input_file_path}")
except PermissionError:
    print(f"错误：无文件读写权限，请检查路径权限 -> {input_file_path}")
except Exception as e:
    print(f"处理过程中发生未知错误：{str(e)}")
