import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import json
from collections import Counter

def main():
    filepath = ""

    print(f"Loading data from {filepath}...")
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error loading JSON: {e}")
        return

    location_counter = Counter()
    org_counter = Counter()
    missing_loc_count = 0
    missing_org_count = 0

    for item in data:
        loc = item.get('location')
        if not loc or str(loc).strip() == "":
            missing_loc_count += 1
        else:
            location_counter[str(loc).strip()] += 1

        org = item.get('org')
        if not org or str(org).strip() == "":
            missing_org_count += 1
        else:
            org_counter[str(org).strip()] += 1

    print(f"\nTotal relays processed: {len(data)}")
    print(f"Relays missing 'location' data: {missing_loc_count}")
    print(f"Relays missing 'org' data: {missing_org_count}")

    print("\n--- Top 20 Locations ---")
    for loc, count in location_counter.most_common(20):
        print(f"{count:5d}  -  {loc}")

    print("\n--- Top 20 Organizations ---")
    for org, count in org_counter.most_common(20):
        print(f"{count:5d}  -  {org}")

if __name__ == '__main__':
    main()
