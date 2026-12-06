import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

import os
import json
import math
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from datetime import datetime


class PositionWiseFeatureProcessor:
    def __init__(self):
        self.norm_params = {
            'set_feature': None,
            'time_feature': None,
            'bandwidth_feature': None
        }
        self.bandwidth_subgroups = [
            (0, 1, 2), (3, 4, 5), (6, 7, 8),
            (9, 10, 11), (12, 13, 14), (15, 16, 17)
        ]

    def fit(self, features, feature_type):
        if feature_type == 'set_feature':
            n_samples, n_dims = features.shape
            self.norm_params[feature_type] = []
            for i in range(n_dims):
                data = features[:, i]
                p1 = np.percentile(data, 1)
                p99 = np.percentile(data, 99)
                filtered_data = data[(data >= p1) & (data <= p99)]
                min_val = np.min(filtered_data)
                max_val = np.max(filtered_data)
                if min_val == max_val:
                    max_val = min_val + 1e-8
                self.norm_params[feature_type].append((min_val, max_val))

        elif feature_type == 'time_feature':
            n_samples, n_rows, n_cols = features.shape
            flattened = features.reshape(n_samples, -1)
            self.norm_params[feature_type] = []
            for i in range(flattened.shape[1]):
                data = flattened[:, i]
                valid_mask = (data != -2.0)
                valid_data = data[valid_mask]
                if len(valid_data) == 0:
                    self.norm_params[feature_type].append((-1.0, 1.0))
                    continue
                p1 = np.percentile(valid_data, 1)
                p99 = np.percentile(valid_data, 99)
                filtered_data = valid_data[(valid_data >= p1) & (valid_data <= p99)]
                min_val = np.min(filtered_data)
                max_val = np.max(filtered_data)
                if min_val == max_val:
                    max_val = min_val + 1e-8
                self.norm_params[feature_type].append((min_val, max_val))

        elif feature_type == 'bandwidth_feature':
            n_samples, n_time_steps, n_dims = features.shape
            flattened = features.reshape(-1, n_dims)
            group_mask = np.ones((flattened.shape[0], 6), dtype=bool)
            for subgroup_idx, (i, j, k) in enumerate(self.bandwidth_subgroups):
                subgroup_zero = (flattened[:, i] == 0) & (flattened[:, j] == 0) & (flattened[:, k] == 0)
                group_mask[:, subgroup_idx] = ~subgroup_zero
            self.norm_params[feature_type] = []
            for pos in range(n_dims):
                subgroup_idx = next(sg_idx for sg_idx, sg in enumerate(self.bandwidth_subgroups) if pos in sg)
                valid_mask = group_mask[:, subgroup_idx]
                valid_data = flattened[valid_mask, pos]
                if len(valid_data) == 0:
                    self.norm_params[feature_type].append((-1.0, 1.0))
                    continue
                p1 = np.percentile(valid_data, 1)
                p99 = np.percentile(valid_data, 99)
                filtered_data = valid_data[(valid_data >= p1) & (valid_data <= p99)]
                min_val = np.min(filtered_data)
                max_val = np.max(filtered_data)
                if min_val == max_val:
                    max_val = min_val + 1e-8
                self.norm_params[feature_type].append((min_val, max_val))

    def transform(self, features, feature_type):
        if feature_type == 'set_feature':
            n_samples, n_dims = features.shape
            transformed = np.zeros_like(features, dtype=np.float32)
            for i in range(n_dims):
                min_val, max_val = self.norm_params[feature_type][i]
                transformed[:, i] = -1 + 2 * (features[:, i] - min_val) / (max_val - min_val)
                transformed[:, i] = np.clip(transformed[:, i], -0.999999, 0.999999)
            return transformed
        elif feature_type == 'time_feature':
            n_samples, n_rows, n_cols = features.shape
            flattened = features.reshape(n_samples, -1)
            transformed_flat = np.zeros_like(flattened, dtype=np.float32)
            for i in range(flattened.shape[1]):
                min_val, max_val = self.norm_params[feature_type][i]
                data = flattened[:, i]
                transformed_flat[:, i] = np.where(data == -2.0, -1.0, data)
                mask = data != -2.0
                if np.any(mask):
                    normalized = -1 + 2 * (data[mask] - min_val) / (max_val - min_val)
                    normalized = np.clip(normalized, -0.999999, 0.999999)
                    transformed_flat[mask, i] = normalized
            return transformed_flat.reshape(n_samples, n_rows, n_cols)
        elif feature_type == 'bandwidth_feature':
            n_samples, n_time_steps, n_dims = features.shape
            transformed = np.zeros_like(features, dtype=np.float32)
            flattened = features.reshape(-1, n_dims)
            group_mask = np.ones((flattened.shape[0], 6), dtype=bool)
            for subgroup_idx, (i, j, k) in enumerate(self.bandwidth_subgroups):
                subgroup_zero = (flattened[:, i] == 0) & (flattened[:, j] == 0) & (flattened[:, k] == 0)
                group_mask[:, subgroup_idx] = ~subgroup_zero
            for pos in range(n_dims):
                subgroup_idx = next(sg_idx for sg_idx, sg in enumerate(self.bandwidth_subgroups) if pos in sg)
                valid_mask = group_mask[:, subgroup_idx].reshape(-1)
                data = flattened[:, pos]
                transformed_data = np.full_like(data, -1.0, dtype=np.float32)
                if np.any(valid_mask):
                    min_val, max_val = self.norm_params[feature_type][pos]
                    valid_data = data[valid_mask]
                    normalized = -1 + 2 * (valid_data - min_val) / (max_val - min_val)
                    normalized = np.clip(normalized, -0.999999, 0.999999)
                    transformed_data[valid_mask] = normalized
                transformed.reshape(-1, n_dims)[:, pos] = transformed_data
            return transformed

class SEBlock1D(nn.Module):

    def __init__(self, channel, reduction=16):
        super(SEBlock1D, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)

class ResBlock1D(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):
        super(ResBlock1D, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = SEBlock1D(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        out = nn.functional.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out += self.shortcut(x)
        out = nn.functional.relu(out)
        return out

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]

class FinalDiscriminator(nn.Module):
    def __init__(self):
        super(FinalDiscriminator, self).__init__()


        self.set_encoder = nn.Sequential(
            nn.Linear(15, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2)
        )


        self.time_input_proj = nn.Linear(6, 64)
        self.time_pos_encoder = PositionalEncoding(d_model=64, max_len=10)
        encoder_layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True)
        self.time_transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.time_output_proj = nn.Linear(64 * 3, 64)


        self.bandwidth_encoder = nn.Sequential(
            nn.Conv1d(18, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),

            ResBlock1D(64, 64, stride=1),
            ResBlock1D(64, 64, stride=1),
            ResBlock1D(64, 128, stride=2),
            ResBlock1D(128, 128, stride=1),
            ResBlock1D(128, 256, stride=2),
            ResBlock1D(256, 256, stride=1),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.LeakyReLU(0.2)
        )


        concat_dim = 64 + 64 + 256

        self.feature_interaction = nn.Sequential(
            nn.Linear(concat_dim, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2)
        )

        self.classification_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(128, 64),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.2),
                nn.Linear(64, 1),
                nn.Sigmoid()
            ),
            nn.Sequential(
                nn.Linear(128, 64),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.2),
                nn.Linear(64, 1),
                nn.Sigmoid()
            ),
            nn.Sequential(
                nn.Linear(128, 64),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.2),
                nn.Linear(64, 1),
                nn.Sigmoid()
            ),
        ])

    def forward(self, features):

        set_feat = self.set_encoder(features['set_feature'])


        time_x = features['time_feature']
        time_x = self.time_input_proj(time_x)


        time_x_t = time_x.transpose(0, 1)
        time_x_pe = self.time_pos_encoder(time_x_t)
        time_x_pe = time_x_pe.transpose(0, 1)

        time_feat = self.time_transformer(time_x_pe)
        time_feat = time_feat.reshape(time_feat.size(0), -1)
        time_feat = self.time_output_proj(time_feat)


        bandwidth_x = features['bandwidth_feature']
        bandwidth_x = bandwidth_x.transpose(1, 2)
        bandwidth_feat = self.bandwidth_encoder(bandwidth_x)


        combined = torch.cat([set_feat, time_feat, bandwidth_feat], dim=1)
        features_encoded = self.feature_interaction(combined)

        outputs = [head(features_encoded) for head in self.classification_heads]
        return torch.mean(torch.cat(outputs, dim=1), dim=1)


def load_feature_data(feature_dir, known_mal_relays=None):
    data_files = [f for f in os.listdir(feature_dir) if f.endswith('.json')]
    samples = []
    invalid_dim_count = 0
    mal_relay_invalid_dim = []

    for f in tqdm(data_files, desc="Loading feature files"):
        try:
            with open(os.path.join(feature_dir, f), 'r', encoding='utf-8') as file:
                content = json.load(file)

            if isinstance(content, list):
                for item in content:
                    if not all(k in item for k in ['ip_port', 'set_feature', 'time_feature', 'bandwidth_feature']):
                        continue


                    set_feat = np.array(item['set_feature'], dtype=np.float32)
                    time_feat = np.array(item['time_feature'], dtype=np.float32)
                    bandwidth_feat = np.array(item['bandwidth_feature'], dtype=np.float32)
                    set_dim = set_feat.shape
                    time_dim = time_feat.shape
                    bandwidth_dim = bandwidth_feat.shape


                    is_mal_relay = known_mal_relays and (item['ip_port'] in known_mal_relays)

                    if set_dim != (15,) or time_dim != (3, 6) or bandwidth_dim != (720, 18):
                        invalid_dim_count += 1
                        err_msg = f"File {f} | IP {item['ip_port']} | Dim mismatch: set={set_dim}, time={time_dim}, bandwidth={bandwidth_dim}"
                        print(f"⚠️  {err_msg}")
                        if is_mal_relay:
                            mal_relay_invalid_dim.append(item['ip_port'])
                            print(f"❌  Known malicious relay {item['ip_port']} has invalid dimension (skipped)")
                        continue


                    samples.append({
                        'ip_port': item['ip_port'],
                        'set_feature': set_feat,
                        'time_feature': time_feat,
                        'bandwidth_feature': bandwidth_feat
                    })

            else:
                if not all(k in content for k in ['ip_port', 'set_feature', 'time_feature', 'bandwidth_feature']):
                    continue

                set_feat = np.array(content['set_feature'], dtype=np.float32)
                time_feat = np.array(content['time_feature'], dtype=np.float32)
                bandwidth_feat = np.array(content['bandwidth_feature'], dtype=np.float32)
                set_dim = set_feat.shape
                time_dim = time_feat.shape
                bandwidth_dim = bandwidth_feat.shape

                is_mal_relay = known_mal_relays and (content['ip_port'] in known_mal_relays)

                if set_dim != (15,) or time_dim != (3, 6) or bandwidth_dim != (720, 18):
                    invalid_dim_count += 1
                    err_msg = f"File {f} | IP {content['ip_port']} | Dim mismatch: set={set_dim}, time={time_dim}, bandwidth={bandwidth_dim}"
                    print(f"⚠️  {err_msg}")
                    if is_mal_relay:
                        mal_relay_invalid_dim.append(content['ip_port'])
                        print(f"❌  Known malicious relay {content['ip_port']} has invalid dimension (skipped)")
                    continue

                samples.append({
                    'ip_port': content['ip_port'],
                    'set_feature': set_feat,
                    'time_feature': time_feat,
                    'bandwidth_feature': bandwidth_feat
                })

        except Exception as e:
            print(f"❌ Failed to load file {f}: {str(e)}")


    print(f"\n📊 Data Loading Summary:")
    print(f"Total valid samples: {len(samples)}")
    print(f"Filtered invalid dimension samples: {invalid_dim_count}")
    if known_mal_relays and mal_relay_invalid_dim:
        print(f"Filtered known malicious relays (invalid dim): {len(mal_relay_invalid_dim)} | List: {mal_relay_invalid_dim}")

    return samples, mal_relay_invalid_dim


def detect_suspicious_relays(
    discriminator_path,
    cache_path,
    feature_dir,
    output_file,
    threshold=0.4,
    mal_relay_path=os.path.join(BASE_DIR, "malicious_node/2025/mal.txt"),
    all_score_file=None
):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Using device: {device}")
    if device.type == "cuda":
        print(f"🔧 GPU name: {torch.cuda.get_device_name(0)}")


    print(f"\n🔧 Loading feature processor from cache: {cache_path}")
    try:
        with np.load(cache_path) as data:
            processor = PositionWiseFeatureProcessor()
            processor.norm_params['set_feature'] = data['norm_params_set']
            processor.norm_params['time_feature'] = data['norm_params_time']
            processor.norm_params['bandwidth_feature'] = data['norm_params_bandwidth']
        print(f"✅ Successfully loaded feature processor (norm params restored)")
    except Exception as e:
        print(f"❌ Failed to load feature processor: {str(e)}")
        return


    print(f"\n🔧 Loading Discriminator model: {discriminator_path}")
    try:
        model = FinalDiscriminator().to(device)
        model.load_state_dict(torch.load(discriminator_path, map_location=device, weights_only=True))
        model.eval()
        print(f"✅ Successfully loaded Discriminator model")
    except Exception as e:
        print(f"❌ Failed to load Discriminator: {str(e)}")
        return


    print(f"\n📥 Loading known malicious relays from {mal_relay_path}")
    if not os.path.exists(mal_relay_path):
        print(f"⚠️  Known malicious relay file not found: {mal_relay_path}")
        known_mal_relays = []
        mal_relay_invalid_dim = []
    else:
        with open(mal_relay_path, 'r', encoding='utf-8') as f:
            known_mal_relays = [line.strip() for line in f if line.strip()]
        print(f"✅ Loaded {len(known_mal_relays)} known malicious relays")


    print(f"\n📥 Loading detection data from {feature_dir}")
    samples, mal_relay_invalid_dim = load_feature_data(feature_dir, known_mal_relays)
    if len(samples) == 0:
        print("❌ No valid samples to detect!")
        return


    def prepare_features(sample_batch):


        set_feat_np = np.array([s['set_feature'] for s in sample_batch])
        time_feat_np = np.array([s['time_feature'] for s in sample_batch])
        bandwidth_feat_np = np.array([s['bandwidth_feature'] for s in sample_batch])


        set_feat_norm = processor.transform(set_feat_np, 'set_feature')
        time_feat_norm = processor.transform(time_feat_np, 'time_feature')
        bandwidth_feat_norm = processor.transform(bandwidth_feat_np, 'bandwidth_feature')


        return {
            'set_feature': torch.from_numpy(set_feat_norm).float().to(device),
            'time_feature': torch.from_numpy(time_feat_norm).float().to(device),
            'bandwidth_feature': torch.from_numpy(bandwidth_feat_norm).float().to(device)
        }


    print(f"\n🚀 Starting detection (threshold={threshold})...")
    suspicious_relays = {}
    all_results = {}
    mal_prob_records = []
    batch_size = 32
    total_batches = (len(samples) + batch_size - 1) // batch_size

    with torch.no_grad():
        for i in tqdm(range(0, len(samples), batch_size), desc="Detecting batches", total=total_batches):
            batch = samples[i:i+batch_size]
            batch_ips = [s['ip_port'] for s in batch]


            batch_features = prepare_features(batch)


            probs = model(batch_features).cpu().numpy()


            for ip_port, prob in zip(batch_ips, probs):
                prob_rounded = round(prob, 4)

                if ip_port in all_results:
                    if prob_rounded > all_results[ip_port]:
                        all_results[ip_port] = prob_rounded
                else:
                    all_results[ip_port] = prob_rounded


                if prob > threshold:
                    if ip_port in suspicious_relays:
                        if prob_rounded > suspicious_relays[ip_port]:
                            suspicious_relays[ip_port] = prob_rounded
                    else:
                        suspicious_relays[ip_port] = prob_rounded


                if ip_port in known_mal_relays:
                    is_detected = prob > threshold
                    mal_prob_records.append({
                        'ip_port': ip_port,
                        'probability': prob_rounded,
                        'is_detected': is_detected
                    })


    print(f"\n=================================================================")
    print(f"📊 Known Malicious Relay Detection Statistics")
    print(f"=================================================================")

    mal_relays_valid = [ip for ip in known_mal_relays if ip not in mal_relay_invalid_dim]
    mal_relays_detected = [r for r in mal_prob_records if r['is_detected']]
    mal_relays_missed = [r for r in mal_prob_records if not r['is_detected']]


    print(f"Total known malicious relays: {len(known_mal_relays)}")
    print(f"Valid dimension (in detection data): {len(mal_relays_valid)}")
    print(f"Invalid dimension (filtered): {len(mal_relay_invalid_dim)}")
    print(f"Detected: {len(mal_relays_detected)} | Missed: {len(mal_relays_missed)}")
    if len(mal_relays_valid) > 0:
        recall_rate = (len(mal_relays_detected) / len(mal_relays_valid)) * 100
        print(f"Recall rate (for valid): {recall_rate:.2f}%")
    else:
        print(f"Recall rate: N/A (no valid known malicious relays in detection data)")


    print(f"\n📋 Detailed Prediction for Known Malicious Relays:")
    if not mal_prob_records:
        print("No known malicious relays found in detection data")
    else:
        for idx, record in enumerate(mal_prob_records, 1):
            status = "✅ Detected" if record['is_detected'] else "❌ Missed"
            print(f"{idx:2d}. IP: {record['ip_port']:20s} | Probability: {record['probability']:6.4f} | {status}")


    print(f"\n💾 Saving results...")

    sorted_suspicious = sorted(suspicious_relays.items(), key=lambda x: x[1], reverse=True)


    with open(output_file, 'w', encoding='utf-8') as f:

        f.write(f"# Suspicious Relays (threshold={threshold}) | Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# IP:Port | Malicious Probability\n")
        f.write(f"# Total: {len(sorted_suspicious)}\n")

        for ip_port, prob in sorted_suspicious:
            f.write(f"{ip_port} | {prob}\n")


    mal_detail_file = os.path.splitext(output_file)[0] + "_malicious_detail.txt"
    with open(mal_detail_file, 'w', encoding='utf-8') as f:
        f.write(f"Known Malicious Relay Prediction Details (threshold={threshold})\n")
        f.write(f"Model used: {os.path.basename(discriminator_path)}\n")
        f.write(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"=================================================================\n")
        f.write(f"Total known malicious relays: {len(known_mal_relays)}\n")
        f.write(f"Valid dimension (in detection data): {len(mal_relays_valid)}\n")
        f.write(f"Detected: {len(mal_relays_detected)} | Missed: {len(mal_relays_missed)}\n")
        if len(mal_relays_valid) > 0:
            f.write(f"Recall rate: {recall_rate:.2f}%\n")
        f.write(f"\nDetailed Records:\n")
        for record in mal_prob_records:
            status = "Detected" if record['is_detected'] else "Missed"
            f.write(f"IP: {record['ip_port']} | Probability: {record['probability']} | Status: {status}\n")

    print(f"✅ Suspicious relays saved to: {output_file} (total: {len(sorted_suspicious)})")
    print(f"✅ Malicious relay details saved to: {mal_detail_file}")


    if all_score_file:
        sorted_all = sorted(all_results.items(), key=lambda x: x[1], reverse=True)
        with open(all_score_file, 'w', encoding='utf-8') as f:
            f.write(f"# All Relays Suspicious Scores | Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"# IP:Port | Malicious Probability\n")
            f.write(f"# Total: {len(sorted_all)}\n")
            for ip_port, prob in sorted_all:
                f.write(f"{ip_port} | {prob}\n")
        print(f"✅ All relay scores saved to: {all_score_file} (total: {len(sorted_all)})")
    print(f"\n🎉 Detection completed!")

if __name__ == "__main__":


    DISCRIMINATOR_PATH = ""
    CACHE_PATH = ""
    FEATURE_DIR = ""
    OUTPUT_FILE = ""
    ALL_SCORE_FILE = ""
    MAL_RELAY_PATH = ""
    DETECTION_THRESHOLD = 0.1


    detect_suspicious_relays(
        discriminator_path=DISCRIMINATOR_PATH,
        cache_path=CACHE_PATH,
        feature_dir=FEATURE_DIR,
        output_file=OUTPUT_FILE,
        threshold=DETECTION_THRESHOLD,
        mal_relay_path=MAL_RELAY_PATH,
        all_score_file=ALL_SCORE_FILE
    )
