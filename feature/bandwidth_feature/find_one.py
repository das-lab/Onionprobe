import re
from datetime import datetime

def parse_datetime(dt_str):

    try:
        return datetime.strptime(dt_str, "%Y-%m-%d-%H-%M-%S")
    except ValueError:
        return None

def load_relay_data(file_path):

    relay_info = []
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()


    relay_blocks = re.split(r'----------------------------------------------------------------------------------------------------', content)

    for block in relay_blocks:
        block = block.strip()
        if not block:
            continue


        relay_match = re.search(r'中继: (.*?)\n', block)
        if not relay_match:
            continue
        relay_name = relay_match.group(1)


        time_fingerprints = []

        fp_matches = re.findall(r'(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})\s+至\s+(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}):\s+(.*?)\n', block)

        for start_str, end_str, fp in fp_matches:
            start_dt = parse_datetime(start_str)
            end_dt = parse_datetime(end_str)
            if start_dt and end_dt:
                time_fingerprints.append({
                    'start': start_dt,
                    'end': end_dt,
                    'fingerprint': fp.strip()
                })

        if time_fingerprints:
            relay_info.append({
                'name': relay_name,
                'time_fps': time_fingerprints
            })

    return relay_info

def query_owner(relay_data, target_time_str, target_fp):

    target_time = parse_datetime(target_time_str)
    if not target_time:
        return "错误：共识时间格式不正确，请使用YYYY-MM-DD-HH-MM-SS格式"

    for relay in relay_data:
        for tf in relay['time_fps']:

            if (tf['start'] <= target_time <= tf['end']) and (tf['fingerprint'] == target_fp):
                return f"共识时间 {target_time_str} 的指纹 {target_fp} 属于中继：{relay['name']}"

    return f"未找到共识时间 {target_time_str} 对应的指纹 {target_fp} 的所属中继"

def main():

    file_path = ""


    print("正在加载中继数据...")
    relay_data = load_relay_data(file_path)
    print(f"成功加载 {len(relay_data)} 个中继数据")


    target_time = input("请输入要查询的共识时间（格式：YYYY-MM-DD-HH-MM-SS）：")
    target_fp = input("请输入要查询的指纹：")


    result = query_owner(relay_data, target_time, target_fp)
    print("\n查询结果：")
    print(result)

if __name__ == "__main__":
    main()
