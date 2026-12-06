import os

def filter_malicious_relays(malicious_fp_path, relay_fp_path, output_path):


    malicious_fingerprints = set()
    try:
        with open(malicious_fp_path, 'r', encoding='utf-8') as f:
            for line in f:

                fingerprint = line.strip()
                if fingerprint:
                    malicious_fingerprints.add(fingerprint)

        print(f"成功读取 {len(malicious_fingerprints)} 个恶意指纹")
    except FileNotFoundError:
        print(f"错误：找不到恶意指纹文件 {malicious_fp_path}")
        return
    except Exception as e:
        print(f"读取恶意指纹文件时出错：{str(e)}")
        return


    malicious_relays = []
    total_relays = 0

    try:
        with open(relay_fp_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                total_relays += 1


                parts = line.split('\t')
                if len(parts) != 2:
                    print(f"警告：格式不正确的行 - {line}")
                    continue

                relay_info, fingerprints_str = parts


                fingerprints = []
                for fp_entry in fingerprints_str.split(','):

                    bracket_index = fp_entry.find('(')
                    if bracket_index != -1:
                        fingerprint = fp_entry[:bracket_index].strip()
                    else:
                        fingerprint = fp_entry.strip()

                    if fingerprint:
                        fingerprints.append(fingerprint)


                has_malicious = False
                for fp in fingerprints:
                    if fp in malicious_fingerprints:
                        has_malicious = True
                        break

                if has_malicious:
                    malicious_relays.append(line)

        print(f"共处理 {total_relays} 个中继，发现 {len(malicious_relays)} 个包含恶意指纹的中继")
    except FileNotFoundError:
        print(f"错误：找不到中继指纹文件 {relay_fp_path}")
        return
    except Exception as e:
        print(f"处理中继指纹文件时出错：{str(e)}")
        return


    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            for relay in malicious_relays:
                f.write(relay + '\n')

        print(f"结果已保存到 {output_path}")
    except Exception as e:
        print(f"保存结果文件时出错：{str(e)}")
        return

if __name__ == "__main__":

    malicious_fingerprint_path = ""
    relay_fingerprint_path = ""
    output_file_path = ""


    filter_malicious_relays(malicious_fingerprint_path, relay_fingerprint_path, output_file_path)
