import json
import re
import math
import argparse
from collections import Counter

def calculate_entropy(s):

    if not s:
        return 0.0

    freq = Counter(s)
    entropy = 0.0
    total = len(s)
    for count in freq.values():
        p = count / total
        entropy -= p * math.log2(p)
    return entropy

def analyze_nickname(nickname):

    if not nickname:
        return [0, 0.0, 0.0, 0.0, 0.0]

    length = len(nickname)
    letters = 0
    digits = 0
    symbols = 0

    for c in nickname:
        if c.isalpha():
            letters += 1
        elif c.isdigit():
            digits += 1
        else:
            symbols += 1

    return [
        length,
        round(letters / length, 4) if length > 0 else 0.0,
        round(digits / length, 4) if length > 0 else 0.0,
        round(symbols / length, 4) if length > 0 else 0.0,
        round(calculate_entropy(nickname), 4)
    ]

def analyze_contactinfo(contact):

    if not contact:
        return [0.0, 0.0, 0.0, 0.0, 0]

    length = len(contact)
    letters = 0
    digits = 0
    symbols = 0

    for c in contact:
        if c.isalpha():
            letters += 1
        elif c.isdigit():
            digits += 1
        else:
            symbols += 1


    has_email = 1 if re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', contact) else 0

    return [
        round(letters / length, 4) if length > 0 else 0.0,
        round(digits / length, 4) if length > 0 else 0.0,
        round(symbols / length, 4) if length > 0 else 0.0,
        round(calculate_entropy(contact), 4),
        has_email
    ]

def main():

    parser = argparse.ArgumentParser(description='增强中继特征数据')
    parser.add_argument('--relay_info_path', type=str, required=True,
                        help='中继信息JSON文件路径')
    parser.add_argument('--set_feature_path', type=str, required=True,
                        help='特征文件路径')

    args = parser.parse_args()


    try:
        with open(args.relay_info_path, 'r', encoding='utf-8') as f:
            relay_info = json.load(f)


        relay_map = {}
        for relay in relay_info:
            ip_port = f"{relay['ip']}:{relay['port']}"
            relay_map[ip_port] = {
                'nickname': relay.get('nickname', ''),
                'contactinfo': relay.get('contactinfo', '')
            }
        print(f"成功加载 {len(relay_map)} 个中继的详细信息")
    except Exception as e:
        print(f"读取中继信息失败: {str(e)}")
        return


    try:
        with open(args.set_feature_path, 'r', encoding='utf-8') as f:
            features = json.load(f)

        enhanced_count = 0
        for item in features:
            ip_port = item['ip_port']
            if ip_port in relay_map:

                info = relay_map[ip_port]


                nickname_features = analyze_nickname(info['nickname'])
                contact_features = analyze_contactinfo(info['contactinfo'])


                item['feature'] = item['feature'] + nickname_features + contact_features
                enhanced_count += 1

        print(f"成功增强 {enhanced_count} 个中继的特征数据")
    except Exception as e:
        print(f"读取或处理特征文件失败: {str(e)}")
        return


    try:
        with open(args.set_feature_path, 'w', encoding='utf-8') as f:
            json.dump(features, f, ensure_ascii=False, indent=2)
        print(f"增强后的特征已保存至 {args.set_feature_path}")
        print("特征维度说明：")
        print("1-5: 原特征（地理位置/机构/端口/Tor版本/平台占比）")
        print("6-10: nickname特征（长度/字母占比/数字占比/符号占比/熵值）")
        print("11-15: contactinfo特征（字母占比/数字占比/符号占比/熵值/是否包含邮箱格式）")
    except Exception as e:
        print(f"保存特征文件失败: {str(e)}")
        return

if __name__ == "__main__":
    main()
