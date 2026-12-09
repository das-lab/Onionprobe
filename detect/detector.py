from abgan_networks import Generator
from pathlib import Path
from evaluation_data import load_labeled_splits
import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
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
                min_val = float(np.min(filtered_data if filtered_data.size else data))
                max_val = float(np.max(filtered_data if filtered_data.size else data))
                if min_val == max_val:
                    max_val = min_val + max(1.0, abs(min_val) * 1e-7)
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
                min_val = float(np.min(filtered_data if filtered_data.size else valid_data))
                max_val = float(np.max(filtered_data if filtered_data.size else valid_data))
                if min_val == max_val:
                    max_val = min_val + max(1.0, abs(min_val) * 1e-7)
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
                min_val = float(np.min(filtered_data if filtered_data.size else valid_data))
                max_val = float(np.max(filtered_data if filtered_data.size else valid_data))
                if min_val == max_val:
                    max_val = min_val + max(1.0, abs(min_val) * 1e-7)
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

DETECTION_THRESHOLD = 0.4


class FocalLoss(nn.Module):
    def __init__(self, gamma=3.0, fp_penalty=2.5, fn_penalty=1.5):
        super().__init__()
        self.gamma = gamma
        self.fp_penalty = fp_penalty
        self.fn_penalty = fn_penalty

    def forward(self, inputs, targets):
        losses = F.binary_cross_entropy(inputs, targets, reduction="none")
        positive = targets == 1
        pt = torch.where(positive, inputs, 1 - inputs)
        penalty = torch.where(positive, self.fn_penalty, self.fp_penalty)
        return (penalty * (1 - pt).pow(self.gamma) * losses).mean()


class CombinedDataset(Dataset):
    def __init__(self, data_dir, split_manifest=None, use_smote=False):
        partitions = load_labeled_splits(data_dir, split_manifest)
        self.processor = PositionWiseFeatureProcessor()
        self.generator_ranges = {0: {}, 1: {}}
        labels = np.asarray([sample["label"] for sample in partitions["train"]])
        for name in self.processor.norm_params:
            training_values = np.stack([sample[name] for sample in partitions["train"]])
            self.processor.fit(training_values, name)
            for label, ranges in self.generator_ranges.items():
                class_values = training_values[labels == label]
                ranges[name] = (class_values.min(axis=0), class_values.max(axis=0))

        for split, samples in partitions.items():
            normal = self._preprocess_samples(sample for sample in samples if sample["label"] == 0)
            malicious = self._preprocess_samples(sample for sample in samples if sample["label"] == 1)
            setattr(self, f"{split}_normal", normal)
            setattr(self, f"{split}_malicious", malicious)
            print(f"{split}: {len(normal)} negative, {len(malicious)} positive")

        self.use_smote = use_smote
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


        for split in ("train", "validation", "test"):
            normal = getattr(self, f"{split}_normal")
            malicious = getattr(self, f"{split}_malicious")
            setattr(self, f"{split}_data", [
                {"features": item, "label": label}
                for label, group in enumerate((normal, malicious)) for item in group
            ])

    def save_preprocessing(self, path):
        keys = {"set_feature": "set", "time_feature": "time", "bandwidth_feature": "bandwidth"}
        np.savez(path, **{
            f"norm_params_{suffix}": self.processor.norm_params[name]
            for name, suffix in keys.items()
        })

    def prepare_generator(self, generator, label, device):
        return DetectorScaleGenerator(generator, self.generator_ranges[label], self.processor, device)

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

    def __len__(self):
        return len(self.train_data)

    def __getitem__(self, idx):
        return self.get_evaluation_item("train", idx)

    def get_evaluation_item(self, split, idx):
        sample = getattr(self, f"{split}_data")[idx]
        return {
            **{name: torch.from_numpy(value).float() for name, value in sample["features"].items()},
            "label": torch.tensor(sample["label"], dtype=torch.float32)
        }


class DetectorScaleGenerator(nn.Module):
    def __init__(self, generator, generator_ranges, processor, device):
        super().__init__()
        self.generator = generator
        for name, (lower, upper) in generator_ranges.items():
            bounds = np.asarray(processor.norm_params[name], dtype=np.float64)
            target_shape = lower.shape if name == "time_feature" else bounds[:, 0].shape
            minimum = bounds[:, 0].reshape(target_shape)
            span = (bounds[:, 1] - bounds[:, 0]).reshape(target_shape)
            ratio = (upper - lower) / span
            shift = 2 * (lower - minimum) / span - 1 + ratio
            self.register_buffer(name + "_ratio", torch.as_tensor(ratio, device=device, dtype=torch.float32))
            self.register_buffer(name + "_shift", torch.as_tensor(shift, device=device, dtype=torch.float32))

    def forward(self, noise):
        return {
            name: (values * getattr(self, name + "_ratio")
                   + getattr(self, name + "_shift")).clamp(-0.999999, 0.999999)
            for name, values in self.generator(noise).items()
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
    def __init__(self, enabled_features=None):
        super(FinalDiscriminator, self).__init__()
        self.enabled_features = enabled_features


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
            nn.Linear(128, 32),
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


        concat_dim = 32 + 64 + 256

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
            nn.Sequential(nn.Linear(128, 1), nn.Sigmoid()) for _ in range(3)
        ])

    def forward(self, features):
        active = self.enabled_features
        reference = features["set_feature"]
        batch_size = reference.size(0)
        set_feat = reference.new_zeros((batch_size, 32))
        time_feat = reference.new_zeros((batch_size, 64))
        bandwidth_feat = reference.new_zeros((batch_size, 256))
        if active is None or "set_feature" in active:
            set_feat = self.set_encoder(reference)
        if active is None or "time_feature" in active:
            time_x = self.time_input_proj(features["time_feature"])
            time_x = self.time_pos_encoder(time_x.transpose(0, 1)).transpose(0, 1)
            time_feat = self.time_transformer(time_x).reshape(batch_size, -1)
            time_feat = self.time_output_proj(time_feat)
        if active is None or "bandwidth_feature" in active:
            bandwidth_feat = self.bandwidth_encoder(features["bandwidth_feature"].transpose(1, 2))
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


    real_normal_count = half_batch if normal_gen is None else int(half_batch * real_normal_ratio)
    if normal_gen is not None:
        real_normal_count = min(real_normal_count, len(dataset.train_normal))
    real_normal_indices = np.random.choice(len(dataset.train_normal), real_normal_count, replace=real_normal_count > len(dataset.train_normal))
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


    real_malicious_count = half_batch if malicious_gen is None else int(half_batch * real_malicious_ratio)
    if malicious_gen is not None:
        real_malicious_count = min(real_malicious_count, len(dataset.train_malicious))
    real_malicious_indices = np.random.choice(len(dataset.train_malicious), real_malicious_count, replace=real_malicious_count > len(dataset.train_malicious))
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


    permutation = torch.randperm(len(labels), device=device)
    for key in features:
        features[key] = features[key][permutation]
    labels = torch.stack(labels)[permutation]

    return features, labels


def final_adversarial_training(data_dir, normal_gen_path, malicious_gen_path,
                              latent_dim=128, batch_size=128, epochs=1500,
                              disc_lr=5e-5, gen_lr=5e-4, adv_weight=1.0,
                              real_normal_ratio=0.8, real_malicious_ratio=0.2,
                              use_normal_gen=True, use_malicious_gen=True, use_smote=False,
                              *, output_dir, split_manifest=None, enabled_features=None, dataset=None):


    if dataset is None:
        dataset = CombinedDataset(data_dir, split_manifest, use_smote=use_smote)
    if batch_size < 2 or batch_size % 2 or epochs < 1:
        raise ValueError("Batch size must be positive and even, and epochs must be positive")
    if not (0 <= real_normal_ratio <= 1 and 0 <= real_malicious_ratio <= 1):
        raise ValueError("Real-sample ratios must be between 0 and 1")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dataset.save_preprocessing(output / "preprocessing.npz")


    normal_generator = None
    malicious_generator = None

    if use_normal_gen:
        normal_generator = Generator(latent_dim).to(device)
        normal_generator.load_state_dict(torch.load(normal_gen_path, map_location=device, weights_only=True))
        normal_generator = dataset.prepare_generator(normal_generator, 0, device)
        print(f"Loaded normal generator: {normal_gen_path}")
    else:
        print("Normal generator disabled by configuration")

    if use_malicious_gen:
        malicious_generator = Generator(latent_dim).to(device)
        malicious_generator.load_state_dict(torch.load(malicious_gen_path, map_location=device, weights_only=True))
        malicious_generator = dataset.prepare_generator(malicious_generator, 1, device)
        print(f"Loaded malicious generator: {malicious_gen_path}")
    else:
        print("Malicious generator disabled by configuration")


    discriminator = FinalDiscriminator(enabled_features=enabled_features).to(device)
    optimizer_d = optim.Adam(discriminator.parameters(), lr=disc_lr, betas=(0.5, 0.999))


    optimizer_g_normal = None
    optimizer_g_malicious = None

    if use_normal_gen:
        optimizer_g_normal = optim.Adam(normal_generator.parameters(), lr=gen_lr, betas=(0.5, 0.999))
    if use_malicious_gen:
        optimizer_g_malicious = optim.Adam(malicious_generator.parameters(), lr=gen_lr, betas=(0.5, 0.999))

    criterion = FocalLoss()


    metrics = []
    evaluation_history = []




    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    total_report_file = output / f"evaluation_{timestamp}.txt"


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
                gen_normal_samples = generate_samples(normal_generator, batch_size, latent_dim, device, with_grad=True)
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
                gen_malicious_samples = generate_samples(malicious_generator, batch_size, latent_dim, device, with_grad=True)
                pred_malicious = discriminator(gen_malicious_samples)

                loss_g_malicious = (pred_malicious - 0.5).square().mean() * adv_weight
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

            torch.save(discriminator.state_dict(), output / f"detector_epoch_{epoch+1}.pt")
            if normal_generator:
                torch.save(normal_generator.generator.state_dict(), output / f"normal_generator_epoch_{epoch+1}.pt")
            if malicious_generator:
                torch.save(malicious_generator.generator.state_dict(), output / f"malicious_generator_epoch_{epoch+1}.pt")


            validation_metrics = evaluate_model(discriminator, dataset, split="validation", epoch=epoch+1)
            evaluation_history.append(validation_metrics)


            with open(total_report_file, 'a', encoding='utf-8') as f:
                f.write(f"Validation Results - Epoch {epoch+1}\n")
                f.write(f"Evaluation Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Accuracy: {validation_metrics['accuracy']:.4f}\n")
                f.write(f"Precision: {validation_metrics['precision']:.4f}\n")
                f.write(f"Recall: {validation_metrics['recall']:.4f}\n")
                f.write(f"F1 Score: {validation_metrics['f1']:.4f}\n")
                f.write(f"AUC: {validation_metrics['auc']:.4f}\n")
                f.write(f"Confusion Matrix:\n{validation_metrics['confusion_matrix']}\n")
                f.write(f"Classification Report:\n{validation_metrics['classification_report']}\n")
                f.write(f"\n{'='*80}\n\n")


    print("\nEvaluating final model on test set...")
    final_test_metrics = evaluate_model(discriminator, dataset, epoch="Final")
    evaluation_history.append(final_test_metrics)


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


    torch.save(discriminator.state_dict(), output / "detector.pt")
    if normal_generator:
        torch.save(normal_generator.generator.state_dict(), output / "normal_generator.pt")
    if malicious_generator:
        torch.save(malicious_generator.generator.state_dict(), output / "malicious_generator.pt")


    with open(output / "training_losses.csv", 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'discriminator_loss', 'normal_generator_loss', 'malicious_generator_loss'])
        for m in metrics:
            writer.writerow([m['epoch'], m['discriminator_loss'], m['normal_generator_loss'], m['malicious_generator_loss']])


    with open(output / "evaluation_metrics.csv", 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['split', 'epoch', 'accuracy', 'precision', 'recall', 'f1', 'auc'])
        for m in evaluation_history:
            writer.writerow([
                m['split'],
                m['epoch'],
                m['accuracy'],
                m['precision'],
                m['recall'],
                m['f1'],
                m['auc']
            ])


    print("\n最终对抗训练完成!")
    print(f"总分类报告文件: {total_report_file}")

    return final_test_metrics


def evaluate_model(discriminator, dataset, batch_size=32, epoch=None, classification_threshold=DETECTION_THRESHOLD, split="test"):

    discriminator.eval()
    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():
        size = len(getattr(dataset, f"{split}_data"))
        for i in range(0, size, batch_size):
            batch_data = [dataset.get_evaluation_item(split, j) for j in range(i, min(i + batch_size, size))]
            features = {
                'set_feature': torch.stack([x['set_feature'] for x in batch_data]).to(device),
                'time_feature': torch.stack([x['time_feature'] for x in batch_data]).to(device),
                'bandwidth_feature': torch.stack([x['bandwidth_feature'] for x in batch_data]).to(device)
            }
            labels = torch.stack([x['label'] for x in batch_data]).cpu().numpy()

            outputs = discriminator(features).cpu().numpy()
            y_prob.extend(outputs)
            y_pred.extend((outputs >= classification_threshold).astype(int))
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
        print(f'{split.title()} results - Epoch {epoch}')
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
        'epoch': epoch,
        'split': split
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train the OnionProbe detector")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--split_manifest", help="CSV with ip_port and split columns")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--normal_gen")
    parser.add_argument("--malicious_gen")
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--disc_lr", type=float, default=5e-5)
    parser.add_argument("--gen_lr", type=float, default=5e-4)
    parser.add_argument("--adv_weight", type=float, default=1.0)
    parser.add_argument("--real_normal_ratio", type=float, default=0.8)
    parser.add_argument("--real_malicious_ratio", type=float, default=0.2)
    parser.add_argument("--no_normal_gen", action="store_true")
    parser.add_argument("--no_malicious_gen", action="store_true")
    parser.add_argument("--use_smote", action="store_true")
    args = parser.parse_args()
    if not args.no_normal_gen and not args.normal_gen:
        parser.error("--normal_gen is required unless --no_normal_gen is set")
    if not args.no_malicious_gen and not args.malicious_gen:
        parser.error("--malicious_gen is required unless --no_malicious_gen is set")
    final_adversarial_training(
        args.data_dir, args.normal_gen, args.malicious_gen,
        output_dir=args.output_dir, split_manifest=args.split_manifest,
        epochs=args.epochs, batch_size=args.batch_size, disc_lr=args.disc_lr,
        gen_lr=args.gen_lr, adv_weight=args.adv_weight,
        real_normal_ratio=args.real_normal_ratio, real_malicious_ratio=args.real_malicious_ratio,
        use_normal_gen=not args.no_normal_gen, use_malicious_gen=not args.no_malicious_gen,
        use_smote=args.use_smote
    )
