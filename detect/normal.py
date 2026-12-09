from abgan_networks import Critic, Generator
from malicious import compute_coverage_loss, compute_diversity_loss
from pathlib import Path
from evaluation_data import load_labeled_splits
import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

import os
import json
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import pickle
from scipy.stats import wasserstein_distance

class NormalDataset(Dataset):
    def __init__(self, samples, scalers=None):
        self.set_features = np.stack([item["set_feature"] for item in samples])
        self.time_features = np.stack([item["time_feature"] for item in samples])
        self.bw_features = np.stack([item["bandwidth_feature"] for item in samples])
        if scalers is None:
            self._fit_and_transform()
        else:
            self.scalers = scalers
            for name, attribute in (("set", "set_features"), ("time", "time_features"), ("bw", "bw_features")):
                values = getattr(self, attribute)
                reference = scalers[name]
                scale = reference["max"] - reference["min"]
                scale = np.where(scale == 0, 1.0, scale)
                scaled = (values.reshape(len(values), -1) - reference["min"]) / scale
                setattr(self, attribute, np.clip(2 * scaled - 1, -1, 1).reshape(values.shape))

    def _scale(self, data, feature_range=(-1, 1)):

        min_val = data.min(axis=0, keepdims=True)
        max_val = data.max(axis=0, keepdims=True)
        scale = max_val - min_val
        scale[scale == 0] = 1.0

        data_std = (data - min_val) / scale
        data_scaled = data_std * (feature_range[1] - feature_range[0]) + feature_range[0]
        return data_scaled, {'min': min_val, 'max': max_val}

    def _fit_and_transform(self):
        print("Scaling features to [-1, 1]...")
        self.set_features, set_params = self._scale(self.set_features)

        B, T1, T2 = self.time_features.shape
        time_flat = self.time_features.reshape(B, -1)
        time_flat, time_params = self._scale(time_flat)
        self.time_features = time_flat.reshape(B, T1, T2)

        B, B1, B2 = self.bw_features.shape
        bw_flat = self.bw_features.reshape(B, -1)
        bw_flat, bw_params = self._scale(bw_flat)
        self.bw_features = bw_flat.reshape(B, B1, B2)

        self.scalers = {
            'set': set_params,
            'time': time_params,
            'bw': bw_params
        }

    def __len__(self):
        return len(self.set_features)

    def __getitem__(self, idx):
        return {
            'set_feature': torch.tensor(self.set_features[idx]),
            'time_feature': torch.tensor(self.time_features[idx]),
            'bandwidth_feature': torch.tensor(self.bw_features[idx])
        }

def compute_gradient_penalty(critic, real_samples, fake_samples, device):
    batch_size = real_samples['set_feature'].size(0)
    alpha = torch.rand(batch_size, 1).to(device)

    interpolates = {}
    for key in real_samples:
        alpha_view = alpha.view(-1, *[1]*(real_samples[key].dim()-1))
        interp = (alpha_view * real_samples[key] + (1 - alpha_view) * fake_samples[key]).requires_grad_(True)
        interpolates[key] = interp

    d_interpolates = critic(interpolates)
    fake = torch.ones(batch_size, 1).to(device)

    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=list(interpolates.values()),
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )

    grad_concat = torch.cat([g.reshape(g.size(0), -1) for g in gradients], dim=1)
    gradient_penalty = ((grad_concat.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty

def calculate_metrics(real_data, fake_data, num_samples=1000):


    n = min(num_samples, real_data.shape[0], fake_data.shape[0])
    idx_r = np.random.choice(real_data.shape[0], n, replace=False)
    idx_f = np.random.choice(fake_data.shape[0], n, replace=False)

    r_sub = real_data[idx_r].reshape(n, -1)
    f_sub = fake_data[idx_f].reshape(n, -1)

    w_dists = []

    for i in range(r_sub.shape[1]):
        dist = wasserstein_distance(r_sub[:, i], f_sub[:, i])
        w_dists.append(dist)

    return np.mean(w_dists)

def train_wgan_gp(data_dir, output_dir, split_manifest=None, epochs=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")


    latent_dim = 128
    batch_size = 256
    n_epochs = 1000 if epochs is None else epochs
    n_critic = 5
    lambda_gp = 10
    lambda_div = 0.1
    lambda_cov = 0.1
    lr = 1e-4
    b1 = 0.0
    b2 = 0.9


    if n_epochs < 1:
        raise ValueError("Epochs must be positive")
    partitions = load_labeled_splits(data_dir, split_manifest)
    dataset = NormalDataset([item for item in partitions["train"] if item["label"] == 0])
    validation = NormalDataset(
        [item for item in partitions["validation"] if item["label"] == 0], dataset.scalers
    )
    del partitions
    n_eval = min(1000, len(validation))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)


    generator = Generator(latent_dim=latent_dim).to(device)
    critic = Critic().to(device)


    optimizer_G = optim.Adam(generator.parameters(), lr=lr, betas=(b1, b2))
    optimizer_C = optim.Adam(critic.parameters(), lr=lr, betas=(b1, b2))


    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    best_w_dist = float('inf')

    for epoch in range(n_epochs):
        for i, real_samples in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{n_epochs}")):

            for k in real_samples:
                real_samples[k] = real_samples[k].to(device)

            cur_batch_size = real_samples['set_feature'].size(0)


            for _ in range(n_critic):
                optimizer_C.zero_grad()

                z = torch.randn(cur_batch_size, latent_dim).to(device)
                fake_samples = generator(z)

                real_validity = critic(real_samples)
                fake_validity = critic(fake_samples)

                gp = compute_gradient_penalty(critic, real_samples, fake_samples, device)


                d_loss = -torch.mean(real_validity) + torch.mean(fake_validity) + lambda_gp * gp
                d_loss.backward()
                optimizer_C.step()


            optimizer_G.zero_grad()

            z = torch.randn(cur_batch_size, latent_dim).to(device)
            fake_samples = generator(z)
            fake_validity, phi_fake = critic(fake_samples, return_features=True)
            with torch.no_grad():
                _, phi_real = critic(real_samples, return_features=True)
            g_loss = (-fake_validity.mean()
                      + lambda_div * compute_diversity_loss(phi_real, phi_fake)
                      + lambda_cov * compute_coverage_loss(fake_samples, real_samples))
            g_loss.backward()
            optimizer_G.step()


        print(f"[Epoch {epoch+1}/{n_epochs}] [D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]")

        if (epoch + 1) % 5 == 0 or epoch + 1 == n_epochs:
            generator.eval()
            with torch.no_grad():
                z_val = torch.randn(n_eval, latent_dim).to(device)
                gen_val = generator(z_val)

                gen_set = gen_val['set_feature'].cpu().numpy()
                gen_time = gen_val['time_feature'].cpu().numpy().reshape(n_eval, -1)
                gen_bw = gen_val['bandwidth_feature'].cpu().numpy().reshape(n_eval, -1)


                idx = np.random.choice(len(validation), n_eval, replace=False)
                real_set = validation.set_features[idx]
                real_time = validation.time_features[idx].reshape(n_eval, -1)
                real_bw = validation.bw_features[idx].reshape(n_eval, -1)


                w_dist_set = calculate_metrics(real_set, gen_set)
                w_dist_time = calculate_metrics(real_time, gen_time)


                n_bw_dims = gen_bw.shape[1]
                bw_sample_cols = np.random.choice(n_bw_dims, 500, replace=False)
                w_dist_bw = calculate_metrics(real_bw[:, bw_sample_cols], gen_bw[:, bw_sample_cols])

                w_dist_avg = (w_dist_set + w_dist_time + w_dist_bw) / 3.0

                print(f"--> Professional Metric: W-Dist [Set: {w_dist_set:.4f} | Time: {w_dist_time:.4f} | BW (sampled): {w_dist_bw:.4f} | Avg: {w_dist_avg:.4f}]")


                if w_dist_avg < best_w_dist:
                    best_w_dist = w_dist_avg
                    torch.save(generator.state_dict(), output / "normal_generator.pt")
                    torch.save(critic.state_dict(), output / "normal_critic.pt")
                    print(f"    [*] New best normal model saved with W-Dist: {best_w_dist:.4f}")
            generator.train()


            if (epoch + 1) % 50 == 0:
                torch.save(generator.state_dict(), output / f"normal_generator_epoch_{epoch+1}.pt")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Pretrain the normal OnionProbe generator")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--split_manifest", help="CSV with ip_port and split columns")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    train_wgan_gp(args.data_dir, args.output_dir, args.split_manifest, args.epochs)
