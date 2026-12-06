import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from tqdm import tqdm
import csv
from datetime import datetime
from imblearn.over_sampling import SMOTE
import math


torch.manual_seed(42)
np.random.seed(42)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")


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

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.8, gamma=2.0, fp_penalty=15, fn_weight=5):
        super(FocalLoss, self).__init__()
        self.alpha = torch.tensor([1 - alpha, alpha], device=device)
        self.gamma = gamma
        self.fp_penalty = fp_penalty
        self.fn_weight = fn_weight

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        targets = targets.long()
        alpha_weight = self.alpha[targets]
        pt = torch.where(targets == 1, inputs, 1 - inputs)
        focal_weight = alpha_weight * (1.0 - pt) ** self.gamma


        fp_mask = (inputs > 0.3) & (targets == 0)
        focal_weight[fp_mask] *= self.fp_penalty


        fn_mask = (inputs < 0.7) & (targets == 1)
        focal_weight[fn_mask] *= self.fn_weight

        loss = focal_weight * BCE_loss
        return loss.mean()

class CombinedDataset(Dataset):

    def __init__(self, data_dir, train_split=0.7, use_cache=True, force_reload=False, use_smote=False):
        print("Loading combined dataset...")
        self.data_dir = data_dir
        self.train_split = train_split
        self.use_cache = use_cache
        self.force_reload = force_reload
        self.use_smote = use_smote
        self.cache_file = ""
        os.makedirs("", exist_ok=True)


        if self.force_reload or not (self.use_cache and self._is_valid_cache()):
            self.normal_samples = self._load_labeled_samples(0)
            self.malicious_samples = self._load_labeled_samples(1)
            self._fit_processor()
            self.processed_normal = self._preprocess_samples(self.normal_samples)
            self.processed_malicious = self._preprocess_samples(self.malicious_samples)
            if self.use_cache:
                self._save_cache()
        else:
            self._load_cache()


        self.train_normal, self.test_normal = self._split_dataset(self.processed_normal)
        self.train_malicious, self.test_malicious = self._split_dataset(self.processed_malicious)


        if self.use_smote:
            print("Applying SMOTE to augment training data...")

            X_train = []
            y_train = []


            for item in self.train_normal:
                flat_feat = np.concatenate([
                    item['set_feature'],
                    item['time_feature'].flatten(),
                    item['bandwidth_feature'].flatten()
                ])
                X_train.append(flat_feat)
                y_train.append(0)

            for item in self.train_malicious:
                flat_feat = np.concatenate([
                    item['set_feature'],
                    item['time_feature'].flatten(),
                    item['bandwidth_feature'].flatten()
                ])
                X_train.append(flat_feat)
                y_train.append(1)

            X_train = np.array(X_train)
            y_train = np.array(y_train)

            print(f"Before SMOTE: Normal={len(self.train_normal)}, Malicious={len(self.train_malicious)}")


            smote = SMOTE(random_state=42)
            X_res, y_res = smote.fit_resample(X_train, y_train)


            self.train_normal = []
            self.train_malicious = []

            set_dim = 15
            time_dim = 18
            bandwidth_dim = 12960


            for i in range(len(y_res)):
                feat_vec = X_res[i]
                set_feat = feat_vec[0:15]
                time_feat = feat_vec[15:15+18].reshape(3, 6)
                bandwidth_feat = feat_vec[15+18:].reshape(720, 18)

                item = {
                    'set_feature': set_feat,
                    'time_feature': time_feat,
                    'bandwidth_feature': bandwidth_feat
                }

                if y_res[i] == 0:
                    self.train_normal.append(item)
                else:
                    self.train_malicious.append(item)

            print(f"After SMOTE: Normal={len(self.train_normal)}, Malicious={len(self.train_malicious)}")


        self.train_data = [{'features': x, 'label': 0} for x in self.train_normal] + \
                         [{'features': x, 'label': 1} for x in self.train_malicious]
        self.test_data = [{'features': x, 'label': 0} for x in self.test_normal] + \
                        [{'features': x, 'label': 1} for x in self.test_malicious]

        print(f"Train set: {len(self.train_normal)} normal, {len(self.train_malicious)} malicious")
        print(f"Test set: {len(self.test_normal)} normal, {len(self.test_malicious)} malicious")
        print(f"Total train samples: {len(self.train_data)}, Total test samples: {len(self.test_data)}")

    def _is_valid_cache(self):
        if not os.path.exists(self.cache_file):
            return False
        try:
            with np.load(self.cache_file) as data:
                required_keys = ['normal_set', 'normal_time', 'normal_bandwidth',
                                'malicious_set', 'malicious_time', 'malicious_bandwidth',
                                'norm_params_set', 'norm_params_time', 'norm_params_bandwidth']
                return all(key in data for key in required_keys)
        except:
            return False

    def _load_labeled_samples(self, label):

        samples = []
        data_files = [f for f in os.listdir(self.data_dir) if f.endswith('.json')]

        for f in tqdm(data_files, desc=f"Loading samples with label {label}"):
            try:
                with open(os.path.join(self.data_dir, f), 'r', encoding='utf-8') as file:
                    content = json.load(file)

                if isinstance(content, list):
                    for item in content:
                        if item.get('label') == label:
                            samples.append({
                                'set_feature': np.array(item.get('set_feature', []), dtype=np.float32),
                                'time_feature': np.array(item.get('time_feature', []), dtype=np.float32),
                                'bandwidth_feature': np.array(item.get('bandwidth_feature', []), dtype=np.float32)
                            })
                else:
                    if content.get('label') == label:
                        samples.append({
                            'set_feature': np.array(content.get('set_feature', []), dtype=np.float32),
                            'time_feature': np.array(content.get('time_feature', []), dtype=np.float32),
                            'bandwidth_feature': np.array(content.get('bandwidth_feature', []), dtype=np.float32)
                        })
            except Exception as e:
                print(f"Failed to load file {f}: {str(e)}")

        return samples

    def _fit_processor(self):

        self.processor = PositionWiseFeatureProcessor()


        all_set = np.array([x['set_feature'] for x in self.normal_samples + self.malicious_samples])
        all_time = np.array([x['time_feature'] for x in self.normal_samples + self.malicious_samples])
        all_bandwidth = np.array([x['bandwidth_feature'] for x in self.normal_samples + self.malicious_samples])

        self.processor.fit(all_set, 'set_feature')
        self.processor.fit(all_time, 'time_feature')
        self.processor.fit(all_bandwidth, 'bandwidth_feature')

    def _preprocess_samples(self, samples):

        processed = []
        for item in samples:
            set_feat = self.processor.transform(np.array([item['set_feature']]), 'set_feature')[0]
            time_feat = self.processor.transform(np.array([item['time_feature']]), 'time_feature')[0]
            bandwidth_feat = self.processor.transform(np.array([item['bandwidth_feature']]), 'bandwidth_feature')[0]
            processed.append({
                'set_feature': set_feat,
                'time_feature': time_feat,
                'bandwidth_feature': bandwidth_feat
            })
        return processed

    def _split_dataset(self, dataset):

        n_samples = len(dataset)
        n_train = int(n_samples * self.train_split)
        return random_split(
            dataset, [n_train, n_samples - n_train],
            generator=torch.Generator().manual_seed(42)
        )

    def _save_cache(self):

        normal_set = np.array([x['set_feature'] for x in self.processed_normal])
        normal_time = np.array([x['time_feature'] for x in self.processed_normal])
        normal_bandwidth = np.array([x['bandwidth_feature'] for x in self.processed_normal])

        malicious_set = np.array([x['set_feature'] for x in self.processed_malicious])
        malicious_time = np.array([x['time_feature'] for x in self.processed_malicious])
        malicious_bandwidth = np.array([x['bandwidth_feature'] for x in self.processed_malicious])

        np.savez(self.cache_file,
                 normal_set=normal_set, normal_time=normal_time, normal_bandwidth=normal_bandwidth,
                 malicious_set=malicious_set, malicious_time=malicious_time, malicious_bandwidth=malicious_bandwidth,
                 norm_params_set=self.processor.norm_params['set_feature'],
                 norm_params_time=self.processor.norm_params['time_feature'],
                 norm_params_bandwidth=self.processor.norm_params['bandwidth_feature'])

    def _load_cache(self):

        with np.load(self.cache_file) as data:

            normal_set = data['normal_set']
            normal_time = data['normal_time']
            normal_bandwidth = data['normal_bandwidth']
            self.processed_normal = [{
                'set_feature': normal_set[i],
                'time_feature': normal_time[i],
                'bandwidth_feature': normal_bandwidth[i]
            } for i in range(len(normal_set))]


            malicious_set = data['malicious_set']
            malicious_time = data['malicious_time']
            malicious_bandwidth = data['malicious_bandwidth']
            self.processed_malicious = [{
                'set_feature': malicious_set[i],
                'time_feature': malicious_time[i],
                'bandwidth_feature': malicious_bandwidth[i]
            } for i in range(len(malicious_set))]


            self.processor = PositionWiseFeatureProcessor()
            self.processor.norm_params['set_feature'] = data['norm_params_set']
            self.processor.norm_params['time_feature'] = data['norm_params_time']
            self.processor.norm_params['bandwidth_feature'] = data['norm_params_bandwidth']

    def __len__(self):
        return len(self.train_data)

    def get_test_length(self):
        return len(self.test_data)

    def __getitem__(self, idx):

        data = self.train_data[idx]
        return {
            'set_feature': torch.from_numpy(data['features']['set_feature']).float(),
            'time_feature': torch.from_numpy(data['features']['time_feature']).float(),
            'bandwidth_feature': torch.from_numpy(data['features']['bandwidth_feature']).float(),
            'label': torch.tensor(data['label'], dtype=torch.float32)
        }

    def get_test_item(self, idx):

        data = self.test_data[idx]
        return {
            'set_feature': torch.from_numpy(data['features']['set_feature']).float(),
            'time_feature': torch.from_numpy(data['features']['time_feature']).float(),
            'bandwidth_feature': torch.from_numpy(data['features']['bandwidth_feature']).float(),
            'label': torch.tensor(data['label'], dtype=torch.float32)
        }


class Generator(nn.Module):

    def __init__(self, latent_dim=128):
        super(Generator, self).__init__()
        self.latent_dim = latent_dim

        self.set_head = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 15),
            nn.Tanh()
        )

        self.time_head = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 3*6),
            nn.Unflatten(1, (3, 6)),
            nn.Tanh()
        )

        self.bandwidth_head = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 2048),
            nn.ReLU(),
            nn.Linear(2048, 720*18),
            nn.Unflatten(1, (720, 18)),
            nn.Tanh()
        )

    def forward(self, z):
        set_feat = self.set_head(z)
        time_feat = self.time_head(z)
        bandwidth_feat = self.bandwidth_head(z)
        return {
            'set_feature': set_feat,
            'time_feature': time_feat,
            'bandwidth_feature': bandwidth_feat
        }

class ChannelAttention(nn.Module):

    def __init__(self, in_channels, reduction_ratio=4):
        super(ChannelAttention, self).__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio, bias=False),
            nn.ReLU(),
            nn.Linear(in_channels // reduction_ratio, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):

        batch_size, channels, _, _ = x.size()

        weight = self.avg_pool(x).view(batch_size, channels)
        weight = self.fc(weight).view(batch_size, channels, 1, 1)

        return x * weight.expand_as(x)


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
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out += self.shortcut(x)
        out = F.relu(out)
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
        time_x = self.time_pos_encoder(time_x.transpose(0, 1)).transpose(0, 1)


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


def generate_samples(generator, num_samples, latent_dim, device, with_grad=False):

    z = torch.randn(num_samples, latent_dim, device=device)
    if with_grad:
        samples = generator(z)
    else:
        with torch.no_grad():
            samples = generator(z)
    return samples


def create_balanced_batch(dataset, normal_gen, malicious_gen, batch_size, latent_dim, device,
                         real_normal_ratio=0.3, real_malicious_ratio=0.3):

    half_batch = batch_size // 2


    real_normal_count = int(half_batch * real_normal_ratio)
    real_normal_count = min(real_normal_count, len(dataset.train_normal))
    real_normal_indices = np.random.choice(len(dataset.train_normal), real_normal_count, replace=False)
    real_normal_samples = [dataset.train_normal[i] for i in real_normal_indices]


    gen_normal_count = half_batch - len(real_normal_samples)
    gen_normal_list = []
    if gen_normal_count > 0:
        gen_normal_samples = generate_samples(normal_gen, gen_normal_count, latent_dim, device)
        for i in range(gen_normal_count):
            gen_sample = {
                'set_feature': gen_normal_samples['set_feature'][i].cpu().detach().numpy(),
                'time_feature': gen_normal_samples['time_feature'][i].cpu().detach().numpy(),
                'bandwidth_feature': gen_normal_samples['bandwidth_feature'][i].cpu().detach().numpy()
            }
            gen_normal_list.append(gen_sample)


    real_malicious_count = int(half_batch * real_malicious_ratio)
    real_malicious_count = min(real_malicious_count, len(dataset.train_malicious))
    real_malicious_indices = np.random.choice(len(dataset.train_malicious), real_malicious_count, replace=False)
    real_malicious_samples = [dataset.train_malicious[i] for i in real_malicious_indices]


    gen_malicious_count = half_batch - len(real_malicious_samples)
    gen_malicious_list = []
    if gen_malicious_count > 0:
        gen_malicious_samples = generate_samples(malicious_gen, gen_malicious_count, latent_dim, device)
        for i in range(gen_malicious_count):
            gen_sample = {
                'set_feature': gen_malicious_samples['set_feature'][i].cpu().detach().numpy(),
                'time_feature': gen_malicious_samples['time_feature'][i].cpu().detach().numpy(),
                'bandwidth_feature': gen_malicious_samples['bandwidth_feature'][i].cpu().detach().numpy()
            }
            gen_malicious_list.append(gen_sample)


    features = {
        'set_feature': [],
        'time_feature': [],
        'bandwidth_feature': []
    }
    labels = []


    for sample in real_normal_samples + gen_normal_list:
        features['set_feature'].append(torch.from_numpy(sample['set_feature']).float().to(device))
        features['time_feature'].append(torch.from_numpy(sample['time_feature']).float().to(device))
        features['bandwidth_feature'].append(torch.from_numpy(sample['bandwidth_feature']).float().to(device))
        labels.append(torch.tensor(0.0, device=device))


    for sample in real_malicious_samples + gen_malicious_list:
        features['set_feature'].append(torch.from_numpy(sample['set_feature']).float().to(device))
        features['time_feature'].append(torch.from_numpy(sample['time_feature']).float().to(device))
        features['bandwidth_feature'].append(torch.from_numpy(sample['bandwidth_feature']).float().to(device))
        labels.append(torch.tensor(1.0, device=device))


    for key in features:
        features[key] = torch.stack(features[key])


    permutation = torch.randperm(len(labels))
    for key in features:
        features[key] = features[key][permutation]
    labels = torch.stack(labels)[permutation]

    return features, labels


def final_adversarial_training(data_dir, normal_gen_path, malicious_gen_path,
                              latent_dim=128, batch_size=64, epochs=1000,
                              disc_lr=1e-4, gen_lr=1e-5, adv_weight=0.1,
                              real_normal_ratio=0.3, real_malicious_ratio=0.3,
                              use_normal_gen=True, use_malicious_gen=True, use_smote=False, force_reload=False):


    dataset = CombinedDataset(data_dir, train_split=0.8, use_smote=use_smote, force_reload=force_reload)


    normal_generator = None
    malicious_generator = None

    if use_normal_gen:
        normal_generator = Generator(latent_dim).to(device)
        normal_generator.load_state_dict(torch.load(normal_gen_path, map_location=device, weights_only=True))
        print(f"Loaded normal generator: {normal_gen_path}")
    else:
        print("Normal generator disabled by configuration")

    if use_malicious_gen:
        malicious_generator = Generator(latent_dim).to(device)
        malicious_generator.load_state_dict(torch.load(malicious_gen_path, map_location=device, weights_only=True))
        print(f"Loaded malicious generator: {malicious_gen_path}")
    else:
        print("Malicious generator disabled by configuration")


    discriminator = FinalDiscriminator().to(device)
    optimizer_d = optim.Adam(discriminator.parameters(), lr=disc_lr, betas=(0.5, 0.999))


    optimizer_g_normal = None
    optimizer_g_malicious = None

    if use_normal_gen:
        optimizer_g_normal = optim.Adam(normal_generator.parameters(), lr=gen_lr, betas=(0.5, 0.999))
    if use_malicious_gen:
        optimizer_g_malicious = optim.Adam(malicious_generator.parameters(), lr=gen_lr, betas=(0.5, 0.999))

    criterion = FocalLoss(alpha=0.8, gamma=3.0)


    metrics = []
    test_metrics_history = []


    os.makedirs("", exist_ok=True)
    os.makedirs("", exist_ok=True)


    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    total_report_file = ""


    with open(total_report_file, 'w', encoding='utf-8') as f:
        f.write(f"Adversarial Training Classification Reports\n")
        f.write(f"Training Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Parameters:\n")
        f.write(f"  Epochs: {epochs}\n")
        f.write(f"  Batch Size: {batch_size}\n")
        f.write(f"  Discriminator LR: {disc_lr}\n")
        f.write(f"  Generator LR: {gen_lr}\n")
        f.write(f"  Adversarial Weight: {adv_weight}\n")
        f.write(f"  Real Normal Ratio: {real_normal_ratio}\n")
        f.write(f"  Real Malicious Ratio: {real_malicious_ratio}\n")
        f.write(f"  Use Normal Generator: {use_normal_gen}\n")
        f.write(f"  Use Malicious Generator: {use_malicious_gen}\n")
        f.write(f"  Device: {device}\n")
        if device.type == "cuda":
            f.write(f"  GPU: {torch.cuda.get_device_name(0)}\n")
        f.write(f"\n{'='*80}\n\n")


    print("\nStarting final adversarial training...")
    for epoch in range(epochs):
        discriminator.train()
        if use_normal_gen and normal_generator is not None:
            normal_generator.train()
        if use_malicious_gen and malicious_generator is not None:
            malicious_generator.train()

        epoch_loss_d = 0.0
        epoch_loss_g_normal = 0.0
        epoch_loss_g_malicious = 0.0
        batch_count = 0


        num_batches = 50
        for _ in tqdm(range(num_batches), desc=f"Epoch {epoch+1}/{epochs}"):

            batch_features, batch_labels = create_balanced_batch(
                dataset, normal_generator, malicious_generator,
                batch_size, latent_dim, device,
                real_normal_ratio, real_malicious_ratio
            )


            optimizer_d.zero_grad()
            outputs = discriminator(batch_features)
            loss_d = criterion(outputs, batch_labels)
            loss_d.backward()
            optimizer_d.step()


            if use_normal_gen and optimizer_g_normal is not None:

                for param in discriminator.parameters():
                    param.requires_grad = False

                optimizer_g_normal.zero_grad()
                gen_normal_samples = generate_samples(normal_generator, batch_size//2, latent_dim, device, with_grad=True)
                pred_normal = discriminator(gen_normal_samples)

                loss_g_normal = criterion(pred_normal, torch.ones_like(pred_normal, device=device)) * adv_weight
                loss_g_normal.backward()
                optimizer_g_normal.step()
                epoch_loss_g_normal += loss_g_normal.item()


                for param in discriminator.parameters():
                    param.requires_grad = True


            if use_malicious_gen and optimizer_g_malicious is not None:

                for param in discriminator.parameters():
                    param.requires_grad = False

                optimizer_g_malicious.zero_grad()
                gen_malicious_samples = generate_samples(malicious_generator, batch_size//2, latent_dim, device, with_grad=True)
                pred_malicious = discriminator(gen_malicious_samples)

                loss_g_malicious = criterion(pred_malicious, torch.zeros_like(pred_malicious, device=device)) * adv_weight
                loss_g_malicious.backward()
                optimizer_g_malicious.step()
                epoch_loss_g_malicious += loss_g_malicious.item()


                for param in discriminator.parameters():
                    param.requires_grad = True


            epoch_loss_d += loss_d.item()
            batch_count += 1


        avg_loss_d = epoch_loss_d / batch_count if batch_count > 0 else 0
        avg_loss_g_normal = epoch_loss_g_normal / batch_count if batch_count > 0 else 0
        avg_loss_g_malicious = epoch_loss_g_malicious / batch_count if batch_count > 0 else 0


        metrics.append({
            'epoch': epoch + 1,
            'discriminator_loss': avg_loss_d,
            'normal_generator_loss': avg_loss_g_normal,
            'malicious_generator_loss': avg_loss_g_malicious
        })


        print(f"Epoch {epoch+1} | D_loss: {avg_loss_d:.6f} | "
              f"G_normal_loss: {avg_loss_g_normal:.6f} | "
              f"G_malicious_loss: {avg_loss_g_malicious:.6f}")


        if (epoch + 1) % 50 == 0:

            torch.save(discriminator.state_dict(), "")
            if normal_generator:
                torch.save(normal_generator.state_dict(), "")
            if malicious_generator:
                torch.save(malicious_generator.state_dict(), "")


            test_metrics = evaluate_model(discriminator, dataset, timestamp=timestamp, epoch=epoch+1)
            test_metrics_history.append(test_metrics)


            with open(total_report_file, 'a', encoding='utf-8') as f:
                f.write(f"Evaluation Results - Epoch {epoch+1}\n")
                f.write(f"Evaluation Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Accuracy: {test_metrics['accuracy']:.4f}\n")
                f.write(f"Precision: {test_metrics['precision']:.4f}\n")
                f.write(f"Recall: {test_metrics['recall']:.4f}\n")
                f.write(f"F1 Score: {test_metrics['f1']:.4f}\n")
                f.write(f"AUC: {test_metrics['auc']:.4f}\n")
                f.write(f"Confusion Matrix:\n{test_metrics['confusion_matrix']}\n")
                f.write(f"Classification Report:\n{test_metrics['classification_report']}\n")
                f.write(f"\n{'='*80}\n\n")


    print("\nEvaluating final model on test set...")
    final_test_metrics = evaluate_model(discriminator, dataset, timestamp=timestamp, epoch="Final")
    test_metrics_history.append(final_test_metrics)


    with open(total_report_file, 'a', encoding='utf-8') as f:
        f.write(f"Final Evaluation Results\n")
        f.write(f"Evaluation Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Accuracy: {final_test_metrics['accuracy']:.4f}\n")
        f.write(f"Precision: {final_test_metrics['precision']:.4f}\n")
        f.write(f"Recall: {final_test_metrics['recall']:.4f}\n")
        f.write(f"F1 Score: {final_test_metrics['f1']:.4f}\n")
        f.write(f"AUC: {final_test_metrics['auc']:.4f}\n")
        f.write(f"Confusion Matrix:\n{final_test_metrics['confusion_matrix']}\n")
        f.write(f"Classification Report:\n{final_test_metrics['classification_report']}\n")
        f.write(f"\n{'='*80}\n")
        f.write(f"Training Completed Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")


    torch.save(discriminator.state_dict(), "")
    if normal_generator:
        torch.save(normal_generator.state_dict(), "")
    if malicious_generator:
        torch.save(malicious_generator.state_dict(), "")


    with open("", 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'discriminator_loss', 'normal_generator_loss', 'malicious_generator_loss'])
        for m in metrics:
            writer.writerow([m['epoch'], m['discriminator_loss'], m['normal_generator_loss'], m['malicious_generator_loss']])


    with open("", 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'accuracy', 'precision', 'recall', 'f1', 'auc'])
        for m in test_metrics_history:
            writer.writerow([
                m['epoch'],
                m['accuracy'],
                m['precision'],
                m['recall'],
                m['f1'],
                m['auc']
            ])


    print("\n最终对抗训练完成!")
    print(f"总分类报告文件: {total_report_file}")


def evaluate_model(discriminator, dataset, batch_size=32, timestamp=None, epoch=None, classification_threshold=0.3):

    discriminator.eval()
    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():
        for i in range(0, dataset.get_test_length(), batch_size):
            batch_data = [dataset.get_test_item(i + j) for j in range(min(batch_size, dataset.get_test_length() - i))]
            features = {
                'set_feature': torch.stack([x['set_feature'] for x in batch_data]).to(device),
                'time_feature': torch.stack([x['time_feature'] for x in batch_data]).to(device),
                'bandwidth_feature': torch.stack([x['bandwidth_feature'] for x in batch_data]).to(device)
            }
            labels = torch.stack([x['label'] for x in batch_data]).cpu().numpy()

            outputs = discriminator(features).cpu().numpy()
            y_prob.extend(outputs)
            y_pred.extend((outputs > classification_threshold).astype(int))
            y_true.extend(labels)


    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else 0.0


    conf_matrix = confusion_matrix(y_true, y_pred)
    class_report = classification_report(y_true, y_pred, digits=4)


    print(f'\n{"="*50}')
    if epoch:
        print(f'Evaluation Results - Epoch {epoch}')
    print(f'{"="*50}')
    print(f'Accuracy: {acc:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall: {recall:.4f}')
    print(f'F1 Score: {f1:.4f}')
    print(f'AUC: {auc:.4f}')
    print(f'Confusion Matrix:\n{conf_matrix}')
    print(f'Classification Report:\n{class_report}')
    print(f'{"="*50}\n')


    discriminator.train()
    return {
        'accuracy': round(float(acc), 4),
        'precision': round(float(precision), 4),
        'recall': round(float(recall), 4),
        'f1': round(float(f1), 4),
        'auc': round(float(auc), 4),
        'confusion_matrix': conf_matrix,
        'classification_report': class_report,
        'epoch': epoch
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='最终对抗训练（结合两个生成器和判别器）')
    parser.add_argument('--data_dir', type=str, default="",
                      help='数据目录路径')
    parser.add_argument('--normal_gen', type=str, default="",
                      help='正常样本生成器权重路径')
    parser.add_argument('--malicious_gen', type=str, default="",
                      help='恶意样本生成器权重路径')
    parser.add_argument('--epochs', type=int, default=2000, help='训练轮次')
    parser.add_argument('--batch_size', type=int, default=128, help='批次大小')
    parser.add_argument('--disc_lr', type=float, default=5e-5, help='判别器学习率')
    parser.add_argument('--gen_lr', type=float, default=5e-4, help='生成器学习率')
    parser.add_argument('--adv_weight', type=float, default=1, help='对抗损失权重')
    parser.add_argument('--real_normal_ratio', type=float, default=0.8,
                      help='正常样本中真实样本的比例')
    parser.add_argument('--real_malicious_ratio', type=float, default=0.2,
                      help='恶意样本中真实样本的比例')
    parser.add_argument('--use_normal_gen', type=bool, default=True,
                      help='是否使用正常样本生成器')
    parser.add_argument('--use_malicious_gen', type=bool, default=True,
                      help='是否使用恶意样本生成器')
    parser.add_argument('--use_smote', action='store_true', help='是否使用SMOTE数据增强')
    parser.add_argument('--force_reload', action='store_true', help='是否强制重新加载数据集缓存')

    args = parser.parse_args()

    final_adversarial_training(
        data_dir=args.data_dir,
        normal_gen_path=args.normal_gen,
        malicious_gen_path=args.malicious_gen,
        epochs=args.epochs,
        batch_size=args.batch_size,
        disc_lr=args.disc_lr,
        gen_lr=args.gen_lr,
        adv_weight=args.adv_weight,
        real_normal_ratio=args.real_normal_ratio,
        real_malicious_ratio=args.real_malicious_ratio,
        use_normal_gen=args.use_normal_gen,
        use_malicious_gen=args.use_malicious_gen,
        use_smote=args.use_smote,
        force_reload=args.force_reload
    )
