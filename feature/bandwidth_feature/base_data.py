import argparse

def main():
    parser = argparse.ArgumentParser(description="处理中继基础数据文件")
    parser.add_argument("--input_file", type=str, required=True, help="输入文件路径")
    parser.add_argument("--output_file", type=str, required=True, help="输出文件路径")

    args = parser.parse_args()

    try:

        with open(args.input_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        processed_lines = []
        for line in lines:

            parts = line.strip().split('\t')


            if len(parts) >= 3:
                ip_port = parts[0]
                last_consensus_path = parts[2]


                filename = last_consensus_path.split('/')[-1]


                time_part = filename.replace('-consensus', '')


                processed_lines.append(f"{ip_port}\t{time_part}\n")
            else:
                print(f"跳过格式不正确的行: {line.strip()}")


        with open(args.output_file, 'w', encoding='utf-8') as f:
            f.writelines(processed_lines)

        print(f"处理完成，结果已保存到: {args.output_file}")

    except FileNotFoundError:
        print(f"错误：找不到文件 {args.input_file}")
    except Exception as e:
        print(f"处理过程中发生错误：{str(e)}")

if __name__ == "__main__":
    main()
