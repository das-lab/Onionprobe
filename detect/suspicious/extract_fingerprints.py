import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import os
import re
from datetime import datetime


SUSPICIOUS_FILE = ""
FINGERPRINT_FILE = ""
OUTPUT_FILE = ""


suspicious_ips = set()
with open(SUSPICIOUS_FILE, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        ip_port = line.split('|')[0].strip()
        suspicious_ips.add(ip_port)

print(f"Loaded {len(suspicious_ips)} suspicious relays")


fingerprints = []
with open(FINGERPRINT_FILE, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split('\t')
        if len(parts) < 2:
            continue
        ip_port = parts[0].replace('_', ':', 1)

        if ip_port in suspicious_ips:
            match = re.match(r'^([A-F0-9]{40})', parts[1])
            if match:
                fingerprints.append(match.group(1))

print(f"Matched: {len(fingerprints)} / {len(suspicious_ips)}")


with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    for fp in fingerprints:
        f.write(f"{fp}\n")

print(f"Saved to: {OUTPUT_FILE}")
