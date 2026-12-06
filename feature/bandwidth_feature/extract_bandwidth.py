import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import json
import glob
import os
from pathlib import Path

target_file = Path("")
out_dir = Path("")
out_dir.mkdir(parents=True, exist_ok=True)

print("Loading targets...")
targets = set()
with open(target_file, 'r') as f:
    for line in f:
        val = line.strip()
        if val:
            targets.add(val)
print(f"Loaded {len(targets)} target IP_PORTs.")

found = set()
file_counter = 0
current_chunk = []
CHUNK_SIZE = 1000

def flush_chunk():
    global file_counter, current_chunk
    if not current_chunk:
        return
    out_file = out_dir / f"processed_relays_{file_counter}.json"
    with open(out_file, 'w') as f:
        json.dump(current_chunk, f, indent=None)
    print(f"Written {out_file.name} with {len(current_chunk)} records.")
    file_counter += 1
    current_chunk = []

def process_dir(d_path):
    files = sorted(glob.glob(os.path.join(d_path, "*.json")))
    print(f"Found {len(files)} files in {d_path}.")
    for idx, file_path in enumerate(files):
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)

            added_from_file = 0
            for item in data:
                ip_port = item.get("ip_port")
                if ip_port in targets and ip_port not in found:
                    found.add(ip_port)
                    current_chunk.append(item)
                    added_from_file += 1
                    if len(current_chunk) >= CHUNK_SIZE:
                        flush_chunk()
            if (idx + 1) % 10 == 0:
                print(f"Processed {idx + 1}/{len(files)} files in {os.path.basename(d_path)}...")
        except Exception as e:
            print(f"Error processing {file_path}: {e}")

print("Processing all_2025...")
process_dir("")
print(f"Found {len(found)} targets after all_2025.")

print("Processing all...")
process_dir("")

flush_chunk()
print(f"Done. Found {len(found)} out of {len(targets)} target IP_PORTs.")
