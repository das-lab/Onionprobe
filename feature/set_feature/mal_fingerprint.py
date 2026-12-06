import os
import argparse
from collections import defaultdict

def load_relay_all_fingerprints(file_path):

    relay_all_fps = {}
    fp_to_relays = defaultdict(list)
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) != 2:
                continue
            relay_id, all_fps_str = parts

            all_fps_list = all_fps_str.split(',')
            clean_fps = set()
            for fp in all_fps_list:

                if '(' in fp:
                    clean_fp = fp.split('(')[0]
                else:
                    clean_fp = fp
                clean_fps.add(clean_fp)

            relay_all_fps[relay_id] = clean_fps

            for fp in clean_fps:
                fp_to_relays[fp].append(relay_id)
    return relay_all_fps, fp_to_relays

def load_malicious_fingerprints(file_path):

    malicious = set()
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            fp = line.strip()
            if fp:
                malicious.add(fp)
    return malicious

def main():

    parser = argparse.ArgumentParser(description='匹配恶意指纹与中继')
    parser.add_argument('--relay_fps_path', type=str, required=True,
                        help='中继指纹文件路径')
    parser.add_argument('--malicious_fps_path', type=str, required=True,
                        help='恶意指纹文件路径')
    parser.add_argument('--output_path', type=str, required=True,
                        help='输出文件路径')

    args = parser.parse_args()


    print("正在加载中继的所有原始指纹...")
    relay_all_fps, fp_to_relays = load_relay_all_fingerprints(args.relay_fps_path)
    print(f"已加载 {len(relay_all_fps)} 个中继的所有原始指纹")


    print("正在加载恶意指纹...")
    malicious_fps = load_malicious_fingerprints(args.malicious_fps_path)
    print(f"已加载 {len(malicious_fps)} 个去重后的恶意指纹")


    print("正在匹配恶意指纹并收集中继所有原始指纹...")

    malicious_relays = {}

    matched_malicious_fps = set()

    for malicious_fp in malicious_fps:
        if malicious_fp in fp_to_relays:

            relays = fp_to_relays[malicious_fp]
            matched_malicious_fps.add(malicious_fp)
            for relay_id in relays:
                if relay_id not in malicious_relays:

                    malicious_relays[relay_id] = {
                        'all_fps': relay_all_fps[relay_id],
                        'malicious_fps': set()
                    }

                malicious_relays[relay_id]['malicious_fps'].add(malicious_fp)


    unmatched_malicious_fps = malicious_fps - matched_malicious_fps


    multi_malicious_relays = {
        relay_id: info for relay_id, info in malicious_relays.items()
        if len(info['malicious_fps']) > 1
    }


    multi_relay_malicious_fps = {}
    for malicious_fp in matched_malicious_fps:
        relays = fp_to_relays[malicious_fp]
        if len(relays) > 1:
            multi_relay_malicious_fps[malicious_fp] = relays


    print(f"正在保存结果（包含中继所有原始指纹）...")

    output_dir = os.path.dirname(args.output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(args.output_path, 'w', encoding='utf-8') as f:

        f.write("# 格式：中继IP_端口\t该中继的所有原始指纹（含非恶意）\t该中继匹配到的恶意指纹\n")

        for relay_id in sorted(malicious_relays.keys()):
            info = malicious_relays[relay_id]
            all_fps_str = ','.join(sorted(info['all_fps']))
            malicious_fps_str = ','.join(sorted(info['malicious_fps']))
            f.write(f"{relay_id}\t{all_fps_str}\t{malicious_fps_str}\n")


    print("\n===== 统计结果 =====")
    print(f"匹配到中继的恶意指纹总数（去重）: {len(matched_malicious_fps)}")
    print(f"匹配到的中继总数: {len(malicious_relays)}")
    print(f"多个恶意指纹（≥2）对应同一个中继的数量: {len(multi_malicious_relays)}")
    print(f"单个恶意指纹对应多个中继的数量: {len(multi_relay_malicious_fps)}")
    print(f"未匹配到任何中继的恶意指纹数: {len(unmatched_malicious_fps)}")


    if multi_malicious_relays:
        print("\n===== 多个恶意指纹对应同一个中继的情况 =====")
        for relay_id, info in list(multi_malicious_relays.items())[:10]:
            print(f"中继: {relay_id}")
            print(f"  所有原始指纹: {','.join(sorted(info['all_fps']))}")
            print(f"  匹配到的恶意指纹: {','.join(sorted(info['malicious_fps']))}")
        if len(multi_malicious_relays) > 10:
            print(f"... 以及 {len(multi_malicious_relays)-10} 个其他中继")

    if multi_relay_malicious_fps:
        print("\n===== 单个恶意指纹对应多个中继的情况 =====")
        for fp, relays in list(multi_relay_malicious_fps.items())[:10]:
            print(f"恶意指纹: {fp}")
            print(f"  对应中继数量: {len(relays)}")
            print(f"  对应中继列表: {', '.join(relays[:5])}")
            if len(relays) > 5:
                print(f"  ... 以及 {len(relays)-5} 个其他中继")
        if len(multi_relay_malicious_fps) > 10:
            print(f"... 以及 {len(multi_relay_malicious_fps)-10} 个其他恶意指纹")

    if unmatched_malicious_fps:
        print(f"\n===== 未匹配到任何中继的恶意指纹 =====")
        print(f"前10个未匹配的恶意指纹: {', '.join(list(unmatched_malicious_fps)[:10])}")
        if len(unmatched_malicious_fps) > 10:
            print(f"... 以及 {len(unmatched_malicious_fps)-10} 个其他未匹配指纹")

    print(f"\n结果已保存到：{args.output_path}（包含中继所有原始指纹）")

if __name__ == "__main__":
    main()
