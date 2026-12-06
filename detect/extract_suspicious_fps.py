import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

import sys
import os

def main():
    suspicious_file = ""
    fingerprint_result_file = ""
    output_file = ""


    suspicious_ips = set()
    with open(suspicious_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            ip_port = line.split('|')[0].strip()

            ip_port_under = ip_port.replace(':', '_')
            suspicious_ips.add(ip_port_under)

    print(f"Loaded {len(suspicious_ips)} suspicious IP:Ports from Discriminator results.")


    target_fps = set()
    with open(fingerprint_result_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split('\t')
            if len(parts) >= 2:
                ip_port = parts[0].strip()
                if ip_port in suspicious_ips:

                    fp_info_list = parts[1:]
                    for fp_info in fp_info_list:

                        fp = fp_info.split('(')[0].strip().upper()
                        if len(fp) == 40:
                            target_fps.add(fp)

    print(f"Extracted {len(target_fps)} unique fingerprints for these suspicious relays.")


    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for fp in sorted(list(target_fps)):
            f.write(f"{fp}\n")

    print(f"✅ Successfully saved fingerprints to: {output_file}")

if __name__ == '__main__':
    main()
