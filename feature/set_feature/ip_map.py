import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


import requests
import json
import time
import socket
import argparse
import os
from typing import List, Dict


API_URL = ""
MAX_REQUESTS_PER_MINUTE = 45
REQUEST_DELAY = 60 / MAX_REQUESTS_PER_MINUTE
MAX_RELAYS_TO_PROCESS = 40000


def validate_ip_address(ip: str) -> bool:

    try:
        socket.inet_aton(ip)
        return True
    except socket.error:
        return False


def parse_input_file(file_path: str) -> List[Dict[str, str]]:

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            relays_data = json.load(f)

        print(f"成功加载文件，共{len(relays_data)}条记录")
        return relays_data

    except FileNotFoundError:
        print(f"错误：输入文件不存在（{file_path}）")
        exit(1)
    except Exception as e:
        print(f"解析文件出错：{str(e)}")
        exit(1)


def load_existing_data(json_file_path: str) -> Dict[str, Dict]:

    if not os.path.exists(json_file_path):
        print(f"提示：现有数据文件不存在（{json_file_path}），将全部进行查询")
        return {}

    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            existing_data = json.load(f)


        existing_dict = {}
        for item in existing_data:
            if "ip" in item and "port" in item:
                key = f"{item['ip']}:{item['port']}"
                existing_dict[key] = item

        print(f"成功加载现有数据文件，共包含{len(existing_dict)}个中继信息")
        return existing_dict

    except Exception as e:
        print(f"警告：加载现有数据文件失败（{str(e)}），将全部进行查询")
        return {}


def query_ip_details(ip: str) -> Dict[str, str]:

    try:

        params = {"fields": "status,message,country,regionName,org"}
        response = requests.get(f"{API_URL}{ip}", params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        if data.get("status") != "success":
            error_msg = data.get("message", "未知错误")
            return {"location": "查询失败", "org": f"失败原因：{error_msg}"}


        country = data.get("country", "").strip()
        region = data.get("regionName", "").strip()
        location_parts = [part for part in [country, region] if part]
        location = ", ".join(location_parts) if location_parts else "未知位置"


        org = data.get("org", "未知组织").strip() or "未知组织"

        return {"location": location, "org": org}

    except requests.exceptions.HTTPError as e:
        if "429" in str(e):

            print(f"IP {ip} 触发限流，等待60秒后重试...")
            time.sleep(60)
            return query_ip_details(ip)
        return {"location": "查询失败", "org": f"HTTP错误：{str(e)}"}
    except requests.exceptions.Timeout:
        return {"location": "查询失败", "org": "请求超时"}
    except Exception as e:
        return {"location": "查询失败", "org": f"错误：{str(e)}"}


def append_to_json_file(item: Dict, file_path: str):

    try:
        data = []
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if content:
                        data = json.loads(content)
            except json.JSONDecodeError:

                print(f"警告：文件 {file_path} 格式损坏，已备份并重新创建")
                os.rename(file_path, f"{file_path}.bak")


        key_to_update = f"{item.get('ip', '')}:{item.get('port', '')}"
        updated = False
        for i, existing_item in enumerate(data):
            if existing_item.get('ip') == item.get('ip') and existing_item.get('port') == item.get('port'):
                data[i] = item
                updated = True
                break

        if not updated:
            data.append(item)

        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    except Exception as e:
        print(f"写入文件失败：{str(e)}")

def batch_process_relays(relays: List[Dict[str, str]], existing_data: Dict[str, Dict], output_file: str, existing_info_file: str, update_existing: bool) -> List[Dict[str, str]]:

    results = []
    total = len(relays)

    print(f"开始处理中继信息（共{total}个中继）")


    queried = 0
    failed = 0
    skipped = 0

    for i, relay in enumerate(relays, 1):
        ip = relay.get("ip", "")
        port = relay.get("port", "")

        print(f"处理 {i}/{total}：{ip}:{port}")


        has_location = relay.get("location") and relay.get("location") != ""
        has_org = relay.get("org") and relay.get("org") != ""


        key = f"{ip}:{port}"
        in_existing = False
        if key in existing_data:
            existing_item = existing_data[key]
            if existing_item.get("location") and existing_item.get("org") and existing_item.get("location") != "查询失败":
                has_location = True
                has_org = True
                in_existing = True

                relay["location"] = existing_item["location"]
                relay["org"] = existing_item["org"]


        if has_location and has_org:
            results.append(relay)
            append_to_json_file(relay, output_file)
            skipped += 1
            print(f"  -> 已有完整信息，跳过")
            continue


        try:
            details = query_ip_details(ip)


            result_entry = relay.copy()
            result_entry.update({
                "location": details["location"],
                "org": details["org"]
            })
            results.append(result_entry)
            queried += 1
            print(f"  -> 查询成功: {details['location']}, {details['org']}")


            append_to_json_file(result_entry, output_file)


            if update_existing and existing_info_file:
                append_to_json_file(result_entry, existing_info_file)

                existing_data[key] = result_entry


            if i < total:
                time.sleep(REQUEST_DELAY)

        except Exception as e:
            print(f"  -> 查询失败: {str(e)}")
            failed += 1
            result_entry = relay.copy()
            result_entry.update({
                "location": "查询失败",
                "org": f"错误：{str(e)}"
            })
            results.append(result_entry)

            append_to_json_file(result_entry, output_file)

    print(f"\n处理完成统计:")
    print(f"  已有完整信息: {skipped}")
    print(f"  新查询成功: {queried}")
    print(f"  查询失败: {failed}")

    return results


def update_existing_data_file(results: List[Dict[str, str]], existing_json_path: str):


    try:
        if os.path.exists(existing_json_path):
            with open(existing_json_path, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
        else:
            existing_data = []
    except Exception as e:
        print(f"警告：加载现有数据文件失败（{str(e)}），将创建新文件")
        existing_data = []

    print(f"调试信息 - update_existing_data_file:")
    print(f"   • 输入结果数量: {len(results)}")
    print(f"   • 现有数据文件中的记录数: {len(existing_data)}")


    existing_dict = {}
    for item in existing_data:
        if "ip" in item and "port" in item:
            key = f"{item['ip']}:{item['port']}"
            existing_dict[key] = item

    print(f"   • 构建的现有数据字典大小: {len(existing_dict)}")


    updated_entries_count = 0
    added_entries_count = 0

    for item in results:
        ip = item.get("ip", "")
        port = item.get("port", "")
        key = f"{ip}:{port}"


        location = item.get("location", "")
        org = item.get("org", "")


        if key in existing_dict:

            if location and location != "":
                existing_dict[key]["location"] = location
            if org and org != "":
                existing_dict[key]["org"] = org
            updated_entries_count += 1
            print(f"  更新了中继: {key}")
        else:

            new_entry = {
                "ip": item["ip"],
                "port": item["port"],
                "nickname": item.get("nickname", ""),
                "tor_version": item.get("tor_version", ""),
                "platform": item.get("platform", ""),
                "contactinfo": item.get("contactinfo", ""),
                "location": location,
                "org": org
            }

            for k, v in item.items():
                if k not in new_entry:
                    new_entry[k] = v

            existing_dict[key] = new_entry
            added_entries_count += 1
            print(f"  添加了新中继: {key}")


    updated_data = list(existing_dict.values())


    try:
        with open(existing_json_path, 'w', encoding='utf-8') as f:
            json.dump(updated_data, f, ensure_ascii=False, indent=2)
        print(f"\n已将新查询的数据更新到原始数据文件: {existing_json_path}")
        print(f"更新条目数: {updated_entries_count}")
        print(f"新增条目数: {added_entries_count}")
    except Exception as e:
        print(f"更新原始数据文件失败：{str(e)}")


def save_results_to_json(results: List[Dict[str, str]], output_path: str):

    try:

        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存至：{output_path}")
    except Exception as e:
        print(f"保存JSON失败：{str(e)}")
        exit(1)


def main():
    parser = argparse.ArgumentParser(description="中继IP信息批量查询工具")
    parser.add_argument("--input_file", type=str, required=True,
                        help="输入文件路径（包含中继IP和端口信息）")
    parser.add_argument("--existing_info_file", type=str, default="",
                        help="现有信息文件路径")
    parser.add_argument("--output_file", type=str, required=True,
                        help="输出文件路径")
    parser.add_argument("--update_existing", action="store_true", default=True,
                        help="是否将新查询的数据更新到原始数据文件中（默认启用）")
    parser.add_argument("--no-update_existing", action="store_false", dest="update_existing",
                        help="禁用更新原始数据文件功能")

    args = parser.parse_args()

    print("===== 中继IP信息批量查询工具 =====")


    relay_list = parse_input_file(args.input_file)
    if not relay_list:
        print("没有有效中继信息，程序退出")
        exit(0)


    existing_data = load_existing_data(args.existing_info_file)


    results = batch_process_relays(relay_list, existing_data, args.output_file, args.existing_info_file, args.update_existing)


    print("\n===== 处理完成 =====")


if __name__ == "__main__":
    main()
