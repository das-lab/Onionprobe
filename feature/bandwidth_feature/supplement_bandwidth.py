import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import json
import glob
import os
from pathlib import Path

target_file = Path("")
out_dir = Path("")
out_dir.mkdir(parents=True, exist_ok=True)

print("Loading original targets...")
targets = set()
with open(target_file, 'r') as f:
    for line in f:
        val = line.strip()
        if val:
            targets.add(val)
print(f"Total targets: {len(targets)}")

print("Determining which IPs have already been found...")
found = set()

existing_files = sorted(glob.glob(str(out_dir / "processed_relays_*.json")))
max_counter = -1

for file_path in existing_files:

    base = os.path.basename(file_path)
    try:
        num = int(base.replace("processed_relays_", "").replace(".json", ""))
        if num > max_counter:
            max_counter = num
    except:
        pass

    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
            for item in data:
                ip_port = item.get("ip_port")
                if ip_port:
                    found.add(ip_port)
    except Exception as e:
        print(f"Error reading {file_path}: {e}")

print(f"Already found: {len(found)}")
missing = targets - found
print(f"Still missing: {len(missing)}")

if len(missing) == 0:
    print("All targets found. Exiting.")
    exit(0)


file_counter = max_counter + 1 if max_counter >= 0 else 0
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
    if not os.path.exists(d_path):
        print(f"Directory {d_path} does not exist.")
        return

    files = sorted(glob.glob(os.path.join(d_path, "*.json")))
    if not files:
        print(f"No JSON files found in {d_path}.")
        return

    print(f"Found {len(files)} files in {d_path}.")
    for idx, file_path in enumerate(files):
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)

            for item in data:
                ip_port = item.get("ip_port")
                if ip_port in missing:
                    missing.remove(ip_port)
                    found.add(ip_port)
                    current_chunk.append(item)
                    if len(current_chunk) >= CHUNK_SIZE:
                        flush_chunk()

            if (idx + 1) % 10 == 0:
                print(f"Processed {idx + 1}/{len(files)} files in {os.path.basename(d_path)}... Remaining missing: {len(missing)}")

        except Exception as e:
            print(f"Error processing {file_path}: {e}")

        if len(missing) == 0:
            print("Found all missing targets! Stopping search.")
            return


months_to_search = ["07", "08", "09", "10", "11", "12"]
base_path = ""

for month in months_to_search:
    dir_name = f"{base_path}/all_2025_{month}"
    print(f"\nProcessing {dir_name}...")
    process_dir(dir_name)
    if len(missing) == 0:
        break

flush_chunk()
print(f"\nDone. Now found {len(found)} out of {len(targets)} target IP_PORTs.")
print(f"Still missing: {len(missing)}")
