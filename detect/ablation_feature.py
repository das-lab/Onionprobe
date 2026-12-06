import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


import os
import sys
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

class CombinedDataset(Dataset):

    def __init__(self, data_dir, train_split=0.7, use_cache=True, force_reload=False):
        print("Loading combined dataset...")
        self.data_dir = data_dir
        self.train_split = train_split
        self.use_cache = use_cache
        self.force_reload = force_reload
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

class ChannelAttention1d(nn.Module):

    def __init__(self, in_channels, reduction_ratio=4):
        super(ChannelAttention1d, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio, bias=False),
            nn.ReLU(),
            nn.Linear(in_channels // reduction_ratio, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        batch_size, channels, _ = x.size()
        weight = self.avg_pool(x).view(batch_size, channels)
        weight = self.fc(weight).view(batch_size, channels, 1)
        return x * weight.expand_as(x)

class FinalDiscriminator(nn.Module):

    def __init__(self, enabled_features=['set_feature', 'time_feature', 'bandwidth_feature']):
        super(FinalDiscriminator, self).__init__()
        self.enabled_features = enabled_features


        self.set_encoder = None
        self.time_encoder = None
        self.bandwidth_encoder = None

        fusion_input_dim = 0

        if 'set_feature' in enabled_features:
            self.set_encoder = nn.Sequential(
                nn.Linear(15, 64),
                nn.LeakyReLU(0.2),
                nn.Linear(64, 32),
                nn.LeakyReLU(0.2)
            )
            fusion_input_dim += 32

        if 'time_feature' in enabled_features:
            self.time_encoder = nn.Sequential(
                nn.Flatten(),
                nn.Linear(3 * 6, 64),
                nn.LeakyReLU(0.2),
                nn.Linear(64, 128),
                nn.LeakyReLU(0.2),
                nn.Linear(128, 64),
                nn.LeakyReLU(0.2)
            )
            fusion_input_dim += 64

        if 'bandwidth_feature' in enabled_features:
            self.bandwidth_encoder = nn.Sequential(
                nn.Conv1d(18, 64, kernel_size=7, stride=2, padding=3),
                nn.LeakyReLU(0.2),
                ChannelAttention1d(64),
                nn.Dropout(0.1),
                nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
                nn.LeakyReLU(0.2),
                ChannelAttention1d(128),
                nn.Conv1d(128, 256, kernel_size=3, stride=2, padding=1),
                nn.LeakyReLU(0.2),
                ChannelAttention1d(256),
                nn.Flatten(),
                nn.Linear(256 * 90, 256),
                nn.LeakyReLU(0.2)
            )
            fusion_input_dim += 256


        self.feature_interaction = nn.Sequential(
            nn.Linear(fusion_input_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
        )


        self.classification_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(128, 1), nn.Sigmoid()),
            nn.Sequential(nn.Linear(128, 1), nn.Sigmoid()),
            nn.Sequential(nn.Linear(128, 1), nn.Sigmoid()),
            nn.Sequential(nn.Linear(128, 1), nn.Sigmoid()),
            nn.Sequential(nn.Linear(128, 1), nn.Sigmoid()),
        ])

    def forward(self, features):
        encoded_features = []

        if 'set_feature' in self.enabled_features and self.set_encoder is not None:
            encoded_features.append(self.set_encoder(features['set_feature']))

        if 'time_feature' in self.enabled_features and self.time_encoder is not None:
            encoded_features.append(self.time_encoder(features['time_feature']))

        if 'bandwidth_feature' in self.enabled_features and self.bandwidth_encoder is not None:
            encoded_features.append(self.bandwidth_encoder(features['bandwidth_feature'].transpose(1, 2)))


        if not encoded_features:
            raise ValueError("No features enabled for discriminator!")

        combined = torch.cat(encoded_features, dim=1)
        features_encoded = self.feature_interaction(combined)


        outputs = [head(features_encoded) for head in self.classification_heads]
        return torch.mean(torch.cat(outputs, dim=1), dim=1)


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.7, gamma=3.0, fp_penalty=15):
        super(FocalLoss, self).__init__()
        self.alpha = torch.tensor([1 - alpha, alpha], device=device)
        self.gamma = gamma
        self.fp_penalty = fp_penalty

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        targets = targets.long()
        alpha_weight = self.alpha[targets]
        pt = torch.where(targets == 1, inputs, 1 - inputs)
        focal_weight = alpha_weight * (1.0 - pt) ** self.gamma


        fp_mask = (inputs > 0.3) & (targets == 0)
        focal_weight[fp_mask] *= self.fp_penalty


        fn_mask = (inputs < 0.7) & (targets == 1)
        focal_weight[fn_mask] *= 15

        loss = focal_weight * BCE_loss
        return loss.mean()


def generate_samples(generator, num_samples, latent_dim, device):

    z = torch.randn(num_samples, latent_dim, device=device)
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


def evaluate_model(discriminator, dataset, batch_size=32):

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
            y_pred.extend((outputs > 0.4).astype(int))
            y_true.extend(labels)


    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else 0.0
    conf_matrix = confusion_matrix(y_true, y_pred)
    class_report = classification_report(y_true, y_pred, digits=4)

    return {
        'accuracy': round(float(acc), 4),
        'precision': round(float(precision), 4),
        'recall': round(float(recall), 4),
        'f1': round(float(f1), 4),
        'auc': round(float(auc), 4),
        'confusion_matrix': conf_matrix,
        'classification_report': class_report
    }


def feature_ablation_training(
    data_dir, normal_gen_path, malicious_gen_path,
    experiment_name, enabled_features,
    latent_dim=128, batch_size=128, epochs=10000,
    disc_lr=5e-5, gen_lr=5e-4, adv_weight=1.0,
    real_normal_ratio=0.9, real_malicious_ratio=0.7,
    use_normal_gen=True, use_malicious_gen=True,
    detailed_report_path=None
):
    print(f"\n{'='*80}")
    print(f"Starting Feature Ablation Experiment: {experiment_name}")
    print(f"Enabled Features: {enabled_features}")
    print(f"{'='*80}\n")


    if not os.path.exists(normal_gen_path):
        print(f"Error: Normal generator model not found at: {normal_gen_path}")
        sys.exit(1)
    if not os.path.exists(malicious_gen_path):
        print(f"Error: Malicious generator model not found at: {malicious_gen_path}")
        sys.exit(1)


    dataset = CombinedDataset(data_dir, train_split=0.8, force_reload=False)


    normal_generator = Generator(latent_dim).to(device)
    normal_generator.load_state_dict(torch.load(normal_gen_path, map_location=device, weights_only=True))

    malicious_generator = Generator(latent_dim).to(device)
    malicious_generator.load_state_dict(torch.load(malicious_gen_path, map_location=device, weights_only=True))


    discriminator = FinalDiscriminator(enabled_features=enabled_features).to(device)
    optimizer_d = optim.Adam(discriminator.parameters(), lr=disc_lr, betas=(0.5, 0.999))


    optimizer_g_normal = optim.Adam(normal_generator.parameters(), lr=gen_lr, betas=(0.5, 0.999))
    optimizer_g_malicious = optim.Adam(malicious_generator.parameters(), lr=gen_lr, betas=(0.5, 0.999))

    criterion = FocalLoss(alpha=0.7, gamma=3.0)


    for epoch in range(epochs):
        discriminator.train()
        normal_generator.train()
        malicious_generator.train()

        epoch_loss_d = 0.0
        batch_count = 0

        num_batches = 50
        for _ in range(num_batches):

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


            if use_normal_gen:
                optimizer_g_normal.zero_grad()
                gen_normal_samples = generate_samples(normal_generator, batch_size//2, latent_dim, device)
                pred_normal = discriminator(gen_normal_samples)
                loss_g_normal = criterion(pred_normal, torch.full_like(pred_normal, 0.5, device=device)) * adv_weight
                loss_g_normal.backward()
                optimizer_g_normal.step()


            if use_malicious_gen:
                optimizer_g_malicious.zero_grad()
                gen_malicious_samples = generate_samples(malicious_generator, batch_size//2, latent_dim, device)
                pred_malicious = discriminator(gen_malicious_samples)
                loss_g_malicious = criterion(pred_malicious, torch.full_like(pred_malicious, 0.5, device=device)) * adv_weight
                loss_g_malicious.backward()
                optimizer_g_malicious.step()

            epoch_loss_d += loss_d.item()
            batch_count += 1

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | D_loss: {epoch_loss_d/batch_count:.6f}")

        if (epoch + 1) % 50 == 0:
            print(f"\n--- Evaluation at Epoch {epoch+1} ---")
            metrics = evaluate_model(discriminator, dataset)
            print(metrics['classification_report'])
            print(f"Accuracy: {metrics['accuracy']}, F1: {metrics['f1']}")
            print("-" * 50 + "\n")

            if detailed_report_path:
                with open(detailed_report_path, 'a', encoding='utf-8') as f:
                    f.write(f"\n--- Experiment: {experiment_name} | Epoch {epoch+1} ---\n")
                    f.write(metrics['classification_report'])
                    f.write(f"Accuracy: {metrics['accuracy']}, F1: {metrics['f1']}\n")
                    f.write("-" * 50 + "\n")


    print("Evaluating model...")
    metrics = evaluate_model(discriminator, dataset)
    print(f"Experiment {experiment_name} Result: Accuracy={metrics['accuracy']}, F1={metrics['f1']}")

    if detailed_report_path:
        with open(detailed_report_path, 'a', encoding='utf-8') as f:
            f.write(f"\n=== Final Result: {experiment_name} ===\n")
            f.write(metrics['classification_report'])
            f.write(f"Accuracy: {metrics['accuracy']}, F1: {metrics['f1']}\n")
            f.write("=" * 80 + "\n")

    return metrics


def run_feature_ablation():
    import argparse
    parser = argparse.ArgumentParser(description='特征消融实验')
    parser.add_argument('--data_dir', type=str, default="")
    parser.add_argument('--normal_gen', type=str, required=True)
    parser.add_argument('--malicious_gen', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=1500)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--disc_lr', type=float, default=5e-5)
    parser.add_argument('--gen_lr', type=float, default=5e-4)
    parser.add_argument('--adv_weight', type=float, default=1.0)
    parser.add_argument('--real_normal_ratio', type=float, default=0.9,
                      help='正常样本中真实样本的比例')
    parser.add_argument('--real_malicious_ratio', type=float, default=0.7,
                      help='恶意样本中真实样本的比例')
    parser.add_argument('--use_normal_gen', type=bool, default=True,
                      help='是否使用正常样本生成器')
    parser.add_argument('--use_malicious_gen', type=bool, default=True,
                      help='是否使用恶意样本生成器')
    args = parser.parse_args()


    configs = [
        {
            'name': 'No Set Feature',
            'features': ['time_feature', 'bandwidth_feature'],
            'desc': 'Removed Set Feature'
        },
        {
            'name': 'No Time Feature',
            'features': ['set_feature', 'bandwidth_feature'],
            'desc': 'Removed Time Feature'
        },
        {
            'name': 'No Bandwidth Feature',
            'features': ['set_feature', 'time_feature'],
            'desc': 'Removed Bandwidth Feature'
        }
    ]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("", exist_ok=True)
    detailed_report_path = ""
    print(f"Detailed classification reports will be saved to: {detailed_report_path}")

    results = []

    for config in configs:
        metrics = feature_ablation_training(
            data_dir=args.data_dir,
            normal_gen_path=args.normal_gen,
            malicious_gen_path=args.malicious_gen,
            experiment_name=config['name'],
            enabled_features=config['features'],
            epochs=args.epochs,
            batch_size=args.batch_size,
            disc_lr=args.disc_lr,
            gen_lr=args.gen_lr,
            adv_weight=args.adv_weight,
            real_normal_ratio=args.real_normal_ratio,
            real_malicious_ratio=args.real_malicious_ratio,
            use_normal_gen=args.use_normal_gen,
            use_malicious_gen=args.use_malicious_gen,
            detailed_report_path=detailed_report_path
        )

        results.append({
            'name': config['name'],
            'desc': config['desc'],
            'features': config['features'],
            'metrics': metrics
        })


    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("", exist_ok=True)
    table_path = ""

    with open(table_path, 'w', encoding='utf-8') as f:
        f.write("Feature Ablation Experiment Results\n")
        f.write("="*100 + "\n")
        f.write(f"{'Experiment':<25} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1 Score':<10} {'AUC':<10}\n")
        f.write("-" * 100 + "\n")

        for res in results:
            m = res['metrics']
            f.write(f"{res['name']:<25} {m['accuracy']:<10.4f} {m['precision']:<10.4f} {m['recall']:<10.4f} {m['f1']:<10.4f} {m['auc']:<10.4f}\n")
        f.write("="*100 + "\n")

    print(f"\nAll experiments completed. Results saved to {table_path}")

if __name__ == "__main__":
    run_feature_ablation()
