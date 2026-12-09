from copy import deepcopy
from pathlib import Path
from detector import CombinedDataset, Generator
import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None
try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None
from imblearn.over_sampling import SMOTE
from tqdm import tqdm
import csv
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = ""
SEED = 42
BATCH_SIZE = 512
EPOCHS = 300
LEARNING_RATE = 1e-3
PATIENCE = 30
TARGET_RECALL = 0.9
THRESHOLD_CANDIDATES = np.arange(0.5, -0.001, -0.01).round(2).tolist()


torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

print(f"Using device: {DEVICE}")


class MLP(nn.Module):

    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 1), nn.Sigmoid()
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.model(x)

class TabNet(nn.Module):

    def __init__(self, input_dim, n_d=64, n_a=64, n_steps=3, gamma=1.3):
        super().__init__()
        self.n_d = n_d; self.n_a = n_a; self.n_steps = n_steps; self.gamma = gamma
        self.feature_transform = nn.Linear(input_dim, n_d + n_a)
        self.attention_transform = nn.Linear(n_a, input_dim, bias=False)
        self.input_to_d = nn.Linear(input_dim, n_d)
        self.output_layer = nn.Linear(n_d, 1)
        self.sigmoid = nn.Sigmoid()
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x):
        batch_size = x.shape[0]
        mask = torch.ones(batch_size, x.shape[1], device=DEVICE)
        out_accum = torch.zeros(batch_size, self.n_d, device=DEVICE)
        for step in range(self.n_steps):
            transformed = self.feature_transform(x * mask)
            d = transformed[:, :self.n_d]
            a = transformed[:, self.n_d:]
            attention = torch.softmax(self.attention_transform(a), dim=1)
            if step > 0: mask = mask * (self.gamma - attention)
            mask = torch.clip(mask, 0, 1)
            x_filtered_d = self.input_to_d(x * attention)
            out_accum += d * x_filtered_d
        return self.sigmoid(self.output_layer(out_accum))

class LocalAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=2, window_size=64):
        super().__init__()
        self.embed_dim = embed_dim; self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.window_size = window_size
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        pad_l = self.window_size // 2
        pad_r = pad_l if self.window_size % 2 != 0 else pad_l - 1

        k_padded = F.pad(k, (0, 0, pad_l, pad_r), mode='constant', value=0)
        v_padded = F.pad(v, (0, 0, pad_l, pad_r), mode='constant', value=0)


        k_window = k_padded.unfold(2, self.window_size, 1)
        v_window = v_padded.unfold(2, self.window_size, 1)
        q = q.unsqueeze(-2)

        q_flat = q.reshape(-1, 1, self.head_dim)
        k_window_flat = k_window.reshape(-1, self.head_dim, self.window_size)

        attn_weights_flat = torch.matmul(q_flat, k_window_flat)
        attn_weights = attn_weights_flat.reshape(batch_size, self.num_heads, seq_len, 1, self.window_size)

        attn_weights = attn_weights / torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32, device=x.device))
        attn_weights = F.softmax(attn_weights, dim=-1)


        attn_weights_flat = attn_weights.reshape(-1, 1, self.window_size)
        v_window_flat = v_window.transpose(-2, -1).reshape(-1, self.window_size, self.head_dim)

        attn_output_flat = torch.matmul(attn_weights_flat, v_window_flat)
        attn_output = attn_output_flat.reshape(batch_size, self.num_heads, seq_len, 1, self.head_dim).squeeze(-2).transpose(1, 2).reshape(batch_size, seq_len, self.embed_dim)
        return self.out_proj(attn_output)

class LightweightEncoderLayer(nn.Module):
    def __init__(self, embed_dim=32, num_heads=2, window_size=64, dropout=0.3):
        super().__init__()
        self.local_attn = LocalAttention(embed_dim, num_heads, window_size)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.feed_forward = nn.Sequential(nn.Linear(embed_dim, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, embed_dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.local_attn(self.norm1(x)))
        x = x + self.dropout(self.feed_forward(self.norm2(x)))
        return x

class FTTransformer(nn.Module):
    def __init__(self, input_dim, embed_dim=8, num_heads=1, num_layers=1, window_size=16, dropout=0.3):
        super().__init__()
        self.input_dim = input_dim
        self.feature_embed = nn.Sequential(nn.Unflatten(1, (self.input_dim, 1)), nn.Linear(1, embed_dim), nn.ReLU())
        self.pos_embed = nn.Parameter(torch.randn(1, self.input_dim, embed_dim))
        nn.init.normal_(self.pos_embed, std=0.02)
        self.encoder = nn.Sequential(*[LightweightEncoderLayer(embed_dim, num_heads, window_size, dropout) for _ in range(num_layers)])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.output_layer = nn.Linear(embed_dim, 1)
        self.sigmoid = nn.Sigmoid()
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x):
        x_embed = self.feature_embed(x)
        x_seq = x_embed + self.pos_embed[:, :x_embed.shape[1], :]
        encoder_out = self.encoder(x_seq)
        pooled = self.pool(encoder_out.permute(0, 2, 1)).squeeze(-1)
        return self.sigmoid(self.output_layer(pooled))

class ResNetMLP(nn.Module):
    class ResBlock(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.block = nn.Sequential(nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.ReLU(), nn.Linear(dim, dim), nn.BatchNorm1d(dim))
            self.relu = nn.ReLU()
        def forward(self, x): return self.relu(x + self.block(x))

    def __init__(self, input_dim):
        super().__init__()
        self.input_layer = nn.Linear(input_dim, 256)
        self.res_blocks = nn.Sequential(self.ResBlock(256), self.ResBlock(256), self.ResBlock(256))
        self.dropout = nn.Dropout(0.3)
        self.output_layer = nn.Linear(256, 1)
        self.sigmoid = nn.Sigmoid()
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.input_layer(x)
        x = self.res_blocks(x)
        x = self.dropout(x)
        return self.sigmoid(self.output_layer(x))

class CNN1D(nn.Module):

    def __init__(self, input_dim, num_channels=[64, 128, 256], kernel_sizes=[3, 5, 7], dropout_rate=0.3):
        super(CNN1D, self).__init__()
        self.input_dim = input_dim
        self.conv_blocks = nn.ModuleList()
        prev_channels = 1
        for i, (channels, kernel_size) in enumerate(zip(num_channels, kernel_sizes)):
            conv_block = nn.Sequential(
                nn.Conv1d(prev_channels, channels, kernel_size=kernel_size, padding=kernel_size//2),
                nn.BatchNorm1d(channels), nn.ReLU(), nn.MaxPool1d(kernel_size=2), nn.Dropout(dropout_rate)
            )
            self.conv_blocks.append(conv_block)
            prev_channels = channels

        dim = input_dim
        for kernel_size in kernel_sizes: dim = dim // 2
        self.conv_output_dim = num_channels[-1] * dim

        self.classifier = nn.Sequential(
            nn.Linear(self.conv_output_dim, 128), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(64, 1), nn.Sigmoid()
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        for conv_block in self.conv_blocks: x = conv_block(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def flatten_multimodal_features(samples):
    X = []
    for sample in tqdm(samples, desc="Flattening features"):
        set_flat = sample["set_feature"].flatten()
        time_flat = sample["time_feature"].flatten()
        bandwidth_flat = sample["bandwidth_feature"].flatten()
        combined = np.concatenate([set_flat, time_flat, bandwidth_flat], axis=0)
        X.append(combined)
    return np.array(X, dtype=np.float32)

def generate_adversarial_data(n_gen_normal, n_gen_malicious, normal_gen_path, malicious_gen_path,
                              device, dataset, batch_size=512):

    print(f"Loading generators from:\n {normal_gen_path}\n {malicious_gen_path}")

    latent_dim = 128
    normal_gen = Generator(latent_dim).to(device)
    malicious_gen = Generator(latent_dim).to(device)

    if os.path.exists(normal_gen_path):
        normal_gen.load_state_dict(torch.load(normal_gen_path, map_location=device, weights_only=True))
    else:
        print(f"Warning: Normal generator not found at {normal_gen_path}")
        return None, None

    if os.path.exists(malicious_gen_path):
        malicious_gen.load_state_dict(torch.load(malicious_gen_path, map_location=device, weights_only=True))
    else:
        print(f"Warning: Malicious generator not found at {malicious_gen_path}")
        return None, None

    normal_gen = dataset.prepare_generator(normal_gen, 0, device).eval()
    malicious_gen = dataset.prepare_generator(malicious_gen, 1, device).eval()

    print(f"Generating {n_gen_normal} normal samples and {n_gen_malicious} malicious samples...")

    gen_samples = []
    gen_labels = []

    with torch.no_grad():

        if n_gen_normal > 0:
            for i in tqdm(range(0, n_gen_normal, batch_size), desc="Generating Normal"):
                current_batch = min(batch_size, n_gen_normal - i)
                z = torch.randn(current_batch, latent_dim, device=device)
                out = normal_gen(z)

                set_feat = out['set_feature'].cpu().numpy()
                time_feat = out['time_feature'].cpu().numpy()
                bw_feat = out['bandwidth_feature'].cpu().numpy()

                for j in range(current_batch):
                    sample = {
                        'set_feature': set_feat[j],
                        'time_feature': time_feat[j],
                        'bandwidth_feature': bw_feat[j]
                    }
                    gen_samples.append(sample)
                    gen_labels.append(0)

                del z, out, set_feat, time_feat, bw_feat
                torch.cuda.empty_cache()


        if n_gen_malicious > 0:
            for i in tqdm(range(0, n_gen_malicious, batch_size), desc="Generating Malicious"):
                current_batch = min(batch_size, n_gen_malicious - i)
                z = torch.randn(current_batch, latent_dim, device=device)
                out = malicious_gen(z)

                set_feat = out['set_feature'].cpu().numpy()
                time_feat = out['time_feature'].cpu().numpy()
                bw_feat = out['bandwidth_feature'].cpu().numpy()

                for j in range(current_batch):
                    sample = {
                        'set_feature': set_feat[j],
                        'time_feature': time_feat[j],
                        'bandwidth_feature': bw_feat[j]
                    }
                    gen_samples.append(sample)
                    gen_labels.append(1)

                del z, out, set_feat, time_feat, bw_feat
                torch.cuda.empty_cache()

    return gen_samples, gen_labels


def check_if_trained(model_name, condition, report_file):
    if not os.path.exists(report_file):
        return False


    signatures = []


    signatures.append(f"[{model_name} - {condition}] Detailed Report:")
    signatures.append(f"[{model_name} - {condition}] Training Finished")


    if condition == 'SMOTE':
        signatures.append(f"[{model_name}] Detailed Report:")

    try:
        with open(report_file, 'r') as f:
            content = f.read()
            for sig in signatures:
                if sig in content:
                    return True
    except Exception as e:
        print(f"Error reading report file: {e}")

    return False

def append_results_to_csv(metrics, csv_file):
    file_exists = os.path.exists(csv_file)
    keys = ['Model', 'Condition', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC', 'Threshold']

    with open(csv_file, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: metrics.get(k, "") for k in keys})

def train_evaluate_ml_model(model_name, model_class, train_X, train_y, test_X, test_y, results_dict, condition, report_file=None):
    if model_class is None:
        print(f"Skipping {model_name} because library is not installed.")
        return None

    if report_file and check_if_trained(model_name, condition, report_file):
        print(f"Skipping {model_name} ({condition}) - Already trained (found in report).")
        return None

    print(f"Training {model_name} ({condition})...")
    start_time = time.time()
    model = model_class()
    if model is None:
        print(f"Skipping {model_name} because its library is unavailable.")
        return None
    model.fit(train_X, train_y)
    train_time = time.time() - start_time

    y_pred = model.predict(test_X)
    try:
        y_pred_proba = model.predict_proba(test_X)[:, 1]
    except:
        y_pred_proba = y_pred

    metrics = {
        "Accuracy": accuracy_score(test_y, y_pred),
        "Precision": precision_score(test_y, y_pred, zero_division=0),
        "Recall": recall_score(test_y, y_pred, zero_division=0),
        "F1-Score": f1_score(test_y, y_pred, zero_division=0),
        "AUC": roc_auc_score(test_y, y_pred_proba)
    }
    print(f"  {model_name}: Acc={metrics['Accuracy']:.4f}, Recall={metrics['Recall']:.4f}, AUC={metrics['AUC']:.4f}, Time={train_time:.2f}s")

    report = classification_report(test_y, y_pred, digits=4)
    print(f"\n[{model_name} - {condition}] Detailed Report:")
    print(report)

    if report_file:
        with open(report_file, "a") as f:
            f.write(f"\n[{model_name} - {condition}] Detailed Report:\n")
            f.write(report)
            f.write("\n" + "="*50 + "\n")

    results_dict[model_name] = metrics
    return model

def predict_probabilities(model, features):
    model.eval()
    loader = DataLoader(TensorDataset(torch.as_tensor(features, dtype=torch.float32)), batch_size=512)
    with torch.no_grad():
        return np.concatenate([
            model(batch.to(DEVICE)).cpu().numpy().reshape(-1)
            for (batch,) in loader
        ])


def train_dl_model(model, train_loader, validation_X, validation_y, epochs, patience,
                   model_name, condition, report_file=None, accum_steps=1):
    model.to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    best_loss = float("inf")
    best_state = None
    stalled = 0
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        for step, (features, labels) in enumerate(train_loader, start=1):
            predictions = model(features.to(DEVICE)).reshape(-1)
            group_start = ((step - 1) // accum_steps) * accum_steps
            group_size = min(accum_steps, len(train_loader) - group_start)
            loss = criterion(predictions, labels.to(DEVICE).float()) / group_size
            loss.backward()
            if step % accum_steps == 0 or step == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()

        scores = predict_probabilities(model, validation_X)
        validation_loss = criterion(
            torch.as_tensor(scores, dtype=torch.float32),
            torch.as_tensor(validation_y, dtype=torch.float32)
        ).item()
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = deepcopy(model.state_dict())
            stalled = 0
        else:
            stalled += 1
            if stalled >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    if report_file:
        with open(report_file, "a", encoding="utf-8") as stream:
            stream.write(f"[{model_name} - {condition}] Training Finished (validation BCE: {best_loss:.6f})\n")
    return model


def evaluate_dl_model(model, validation_X, validation_y, test_X, test_y, thresholds):
    validation_scores = predict_probabilities(model, validation_X)
    threshold = next(
        (value for value in thresholds
         if recall_score(validation_y, validation_scores >= value, zero_division=0) >= TARGET_RECALL),
        0.5
    )
    scores = predict_probabilities(model, test_X)
    predictions = scores >= threshold
    return {
        "Accuracy": accuracy_score(test_y, predictions),
        "Precision": precision_score(test_y, predictions, zero_division=0),
        "Recall": recall_score(test_y, predictions, zero_division=0),
        "F1-Score": f1_score(test_y, predictions, zero_division=0),
        "AUC": roc_auc_score(test_y, scores),
        "Threshold": threshold
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate OnionProbe baselines")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--split_manifest", help="CSV with ip_port and split columns")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--normal_gen", required=True)
    parser.add_argument("--malicious_gen", required=True)
    args = parser.parse_args()
    for path in (args.normal_gen, args.malicious_gen):
        if not Path(path).is_file():
            parser.error(f"Generator checkpoint does not exist: {path}")
    output = Path(args.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    report_file = output / "baseline_report.txt"
    print(f"Detailed classification reports will be saved to: {report_file}")


    dataset = CombinedDataset(args.data_dir, args.split_manifest)


    print("Flattening real data...")
    train_X_real = flatten_multimodal_features(dataset.train_normal + dataset.train_malicious)
    train_y_real = np.array([0]*len(dataset.train_normal) + [1]*len(dataset.train_malicious))

    validation_X = flatten_multimodal_features(dataset.validation_normal + dataset.validation_malicious)
    validation_y = np.array([0] * len(dataset.validation_normal) + [1] * len(dataset.validation_malicious))
    test_X = flatten_multimodal_features(dataset.test_normal + dataset.test_malicious)
    test_y = np.array([0]*len(dataset.test_normal) + [1]*len(dataset.test_malicious))


    scaler = StandardScaler()
    train_X_real_scaled = scaler.fit_transform(train_X_real)
    validation_X_scaled = scaler.transform(validation_X)
    test_X_scaled = scaler.transform(test_X)
    input_dim = train_X_real_scaled.shape[1]


    final_results = []


    print("\n>>> Starting Condition A: SMOTE Augmentation")
    smote = SMOTE(random_state=SEED)
    train_X_smote, train_y_smote = smote.fit_resample(train_X_real_scaled, train_y_real)
    print(f"SMOTE Training Set Size: {train_X_smote.shape}")


    ml_models = {
        "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
        "Random Forest": lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1),
        "XGBoost": lambda: XGBClassifier(use_label_encoder=False, eval_metric='logloss') if XGBClassifier else None,
        "LightGBM": lambda: LGBMClassifier(verbose=-1) if LGBMClassifier else None,
        "CatBoost": lambda: CatBoostClassifier(verbose=0) if CatBoostClassifier else None
    }


    output_file = output / "baseline_metrics.csv"

    for name, model_cls in ml_models.items():
        if model_cls is None: continue
        res = {}

        train_evaluate_ml_model(name, model_cls, train_X_smote, train_y_smote, test_X_scaled, test_y, res, "SMOTE", report_file=report_file)


        if name in res:
            metrics = res[name]
            metrics['Model'] = name
            metrics['Condition'] = 'SMOTE'
            final_results.append(metrics)
            append_results_to_csv(metrics, output_file)


    dl_models = {
        "Deep MLP": lambda: MLP(input_dim),
        "TabNet": lambda: TabNet(input_dim),
        "FT-Transformer": lambda: FTTransformer(input_dim),
        "ResNet-MLP": lambda: ResNetMLP(input_dim),
        "1D-CNN": lambda: CNN1D(input_dim)
    }

    train_dataset_smote = TensorDataset(
        torch.tensor(train_X_smote, dtype=torch.float32),
        torch.tensor(train_y_smote, dtype=torch.float32)
    )
    train_loader_smote = DataLoader(train_dataset_smote, batch_size=BATCH_SIZE, shuffle=True)

    for name, model_builder in dl_models.items():
        if check_if_trained(name, "SMOTE", report_file):
            print(f"Skipping {name} (SMOTE) - Already trained.")
            continue

        print(f"Training {name} (SMOTE)...")
        model = model_builder().to(DEVICE)


        current_batch_size = BATCH_SIZE
        if name in ["FT-Transformer", "TabNet", "1D-CNN"]:
            current_batch_size = 8

        train_loader_current = DataLoader(train_dataset_smote, batch_size=current_batch_size, shuffle=True)

        model = train_dl_model(model, train_loader_current, validation_X_scaled, validation_y, EPOCHS, PATIENCE, name, "SMOTE", report_file=report_file, accum_steps=8 if name in ["FT-Transformer", "TabNet", "1D-CNN"] else 1)
        metrics = evaluate_dl_model(model, validation_X_scaled, validation_y, test_X_scaled, test_y, THRESHOLD_CANDIDATES)
        print(f"  {name}: Acc={metrics['Accuracy']:.4f}, Recall={metrics['Recall']:.4f}, AUC={metrics['AUC']:.4f}")
        metrics['Model'] = name
        metrics['Condition'] = 'SMOTE'
        final_results.append(metrics)
        append_results_to_csv(metrics, output_file)


        del model
        torch.cuda.empty_cache()


    print("\n>>> Starting Condition B: Adversarial Augmentation")


    normal_gen_path = args.normal_gen
    malicious_gen_path = args.malicious_gen


    n_normal_original = len(dataset.train_normal)
    n_malicious_original = len(dataset.train_malicious)

    n_real_normal_use = int(n_normal_original * 0.99)
    n_gen_normal = n_normal_original - n_real_normal_use

    n_target_malicious = n_normal_original
    n_gen_malicious = max(0, n_target_malicious - n_malicious_original)

    print(f"Data Strategy:")
    print(f"  Normal: {n_real_normal_use} Real (90%) + {n_gen_normal} Gen (10%) = {n_normal_original} Total")
    print(f"  Malicious: {n_malicious_original} Real (100%) + {n_gen_malicious} Gen = {n_target_malicious} Total")

    gen_samples, gen_labels = generate_adversarial_data(
        n_gen_normal, n_gen_malicious, normal_gen_path, malicious_gen_path, DEVICE, dataset
    )

    if gen_samples is not None:
        print("Flattening generated data...")
        gen_X = flatten_multimodal_features(gen_samples)
        gen_y = np.array(gen_labels)


        train_X_real_normal = train_X_real[:n_normal_original]
        train_X_real_malicious = train_X_real[n_normal_original:]


        indices_normal = np.arange(n_normal_original)
        np.random.shuffle(indices_normal)
        indices_normal_use = indices_normal[:n_real_normal_use]

        train_X_real_normal_use = train_X_real_normal[indices_normal_use]
        train_y_real_normal_use = train_y_real[:n_normal_original][indices_normal_use]


        train_X_real_malicious_use = train_X_real_malicious
        train_y_real_malicious_use = train_y_real[n_normal_original:]


        train_X_combined = np.concatenate([train_X_real_normal_use, train_X_real_malicious_use, gen_X], axis=0)
        train_y_combined = np.concatenate([train_y_real_normal_use, train_y_real_malicious_use, gen_y], axis=0)


        scaler_adv = StandardScaler()
        train_X_adv_scaled = scaler_adv.fit_transform(train_X_combined)
        validation_X_adv_scaled = scaler_adv.transform(validation_X)
        test_X_adv_scaled = scaler_adv.transform(test_X)

        print(f"Adversarial Training Set Size: {train_X_adv_scaled.shape}")


        for name, model_cls in ml_models.items():
            if model_cls is None: continue
            res = {}

            train_evaluate_ml_model(name, model_cls, train_X_adv_scaled, train_y_combined, test_X_adv_scaled, test_y, res, "Adversarial", report_file=report_file)

            if name in res:
                metrics = res[name]
                metrics['Model'] = name
                metrics['Condition'] = 'Adversarial'
                final_results.append(metrics)
                append_results_to_csv(metrics, output_file)


        train_dataset_adv = TensorDataset(
            torch.tensor(train_X_adv_scaled, dtype=torch.float32),
            torch.tensor(train_y_combined, dtype=torch.float32)
        )
        train_loader_adv = DataLoader(train_dataset_adv, batch_size=BATCH_SIZE, shuffle=True)

        for name, model_builder in dl_models.items():
            if check_if_trained(name, "Adversarial", report_file):
                print(f"Skipping {name} (Adversarial) - Already trained.")
                continue

            print(f"Training {name} (Adversarial)...")
            model = model_builder().to(DEVICE)


            current_batch_size = BATCH_SIZE
            if name in ["FT-Transformer", "TabNet", "1D-CNN"]:
                current_batch_size = 8
            train_loader_current = DataLoader(train_dataset_adv, batch_size=current_batch_size, shuffle=True)

            model = train_dl_model(model, train_loader_current, validation_X_adv_scaled, validation_y, EPOCHS, PATIENCE, name, "Adversarial", report_file=report_file, accum_steps=8 if name in ["FT-Transformer", "TabNet", "1D-CNN"] else 1)
            metrics = evaluate_dl_model(model, validation_X_adv_scaled, validation_y, test_X_adv_scaled, test_y, THRESHOLD_CANDIDATES)
            print(f"  {name}: Acc={metrics['Accuracy']:.4f}, Recall={metrics['Recall']:.4f}, AUC={metrics['AUC']:.4f}")
            metrics['Model'] = name
            metrics['Condition'] = 'Adversarial'
            final_results.append(metrics)
            append_results_to_csv(metrics, output_file)


            del model
            torch.cuda.empty_cache()

    else:
        print("Failed to generate adversarial samples.")


    print(f"\nExperiment finished. Results saved to {output_file}")

if __name__ == "__main__":
    main()
