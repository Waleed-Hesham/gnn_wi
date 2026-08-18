#################################################
## 0. Setup
#################################################
import os
import re
import glob
import random
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score
from tqdm.auto import tqdm
from pathlib import Path
import json

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

#################################################
## 1. Dataset layout & train/test split
#################################################
DATA_ROOT = "./line_crops/"

def parse_writer_id(filename):
    """Historical-WI filenames look like '1234_5.jpg' (writerID_pageID)."""
    base = os.path.basename(Path(filename).parent)
    m = re.match(r"(\d+)", base)
    if m is None:
        raise ValueError(f"Cannot parse writer id from {filename}")
    return m.group(1)

def list_images(folder):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder, e)))
    return sorted(files)

all_images_folders = sorted(list(Path(DATA_ROOT).iterdir()))
print(f"Found {len(all_images_folders)} images")

train_images_folders = [image_folder for i, image_folder in enumerate(all_images_folders) if i % 5 != 0]
test_images_folders  = all_images_folders[::5]
print(f"Found {len(train_images_folders)} train page images, {len(test_images_folders)} test page images")

train_files = [image for folder in train_images_folders for image in list_images(folder)]
test_files = [image for folder in test_images_folders for image in list_images(folder)]
print(f"Found {len(train_files)} train word images, {len(test_files)} test word images")

val_files = train_files[::10]
val_writers = [parse_writer_id(f) for f in val_files]
train_files_supervised = [f for i, f in enumerate(train_files) if i % 10 != 0]
train_writers_supervised = [parse_writer_id(f) for i, f in enumerate(train_files) if i % 10 != 0]
if len(train_files_supervised) == 0:
    train_files_supervised = train_files
    train_writers_supervised = [parse_writer_id(f) for f in train_files_supervised]
if len(val_files) == 0:
    val_files = train_files_supervised[:1]
    val_writers = train_writers_supervised[:1]
print(f"Supervised split -> train: {len(train_files_supervised)} words, val: {len(val_files)} words")

train_writers = [parse_writer_id(f) for f in train_files]
test_writers  = [parse_writer_id(f) for f in test_files]
print(f"Unique train writers: {len(set(train_writers))}, unique test writers: {len(set(test_writers))}")

#################################################
## 2. Preprocessing
#################################################
def load_binary_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    # Ensure ink = 255, background = 0 (invert if the scan is ink-on-white)
    if img.mean() > 127:
        img = 255 - img
    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    return img

def remove_small_components(img, min_size=15):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(img, connectivity=8)
    clean = np.zeros_like(img)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_size:
            clean[labels == i] = 255
    return clean

def crop_to_ink(img, pad=10):
    ys, xs = np.where(img > 0)
    if len(xs) == 0:
        return img
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, img.shape[1])
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, img.shape[0])
    return img[y0:y1, x0:x1]

def preprocess(path):
    img = load_binary_image(path)
    img = remove_small_components(img, min_size=15)
    img = crop_to_ink(img, pad=10)
    return img

#################################################
## 3. Graph construction
#################################################
SIFT = cv2.SIFT_create(nfeatures=800, contrastThreshold=0.02, edgeThreshold=15)
K_NEIGHBORS = 8

def extract_rootsift_keypoints(img, max_keypoints=800):
    kps, desc = SIFT.detectAndCompute(img, None)
    if desc is None or len(kps) == 0:
        return None, None
    # RootSIFT: L1-normalize then sqrt
    desc = desc / (np.linalg.norm(desc, ord=1, axis=1, keepdims=True) + 1e-7)
    desc = np.sqrt(desc)
    coords = np.array([kp.pt for kp in kps], dtype=np.float32)  # (N, 2) -> (x, y)
    if len(kps) > max_keypoints:
        idx = np.random.choice(len(kps), max_keypoints, replace=False)
        coords, desc = coords[idx], desc[idx]
    return coords, desc

def build_knn_edges(coords, k=K_NEIGHBORS):
    n = len(coords)
    k_eff = min(k, n - 1)
    nn_model = NearestNeighbors(n_neighbors=k_eff + 1).fit(coords)
    _, indices = nn_model.kneighbors(coords)
    src, dst, edge_attr = [], [], []
    for i in range(n):
        for j in indices[i, 1:]:  # skip self (first neighbor)
            dx, dy = coords[j] - coords[i]
            dist = float(np.hypot(dx, dy))
            angle = float(np.arctan2(dy, dx))
            src.append(i); dst.append(j)
            edge_attr.append([dist, angle])
    return np.array([src, dst], dtype=np.int64), np.array(edge_attr, dtype=np.float32)

def normalize_edge_attr(edge_attr, img_shape):
    diag = float(np.hypot(*img_shape))
    edge_attr = edge_attr.copy()
    edge_attr[:, 0] = edge_attr[:, 0] / diag          # distance -> [0, ~1]
    edge_attr[:, 1] = edge_attr[:, 1] / np.pi         # angle -> [-1, 1]
    return edge_attr

def image_to_graph(path, k=K_NEIGHBORS):
    img = preprocess(path)
    coords, desc = extract_rootsift_keypoints(img)
    if desc is None or len(desc) < 3:
        return None
    edge_index, edge_attr = build_knn_edges(coords, k=k)
    edge_attr = normalize_edge_attr(edge_attr, img.shape)
    # normalize node coords to [0, 1] as extra positional features
    norm_coords = coords / np.array([img.shape[1], img.shape[0]], dtype=np.float32)
    x = np.concatenate([desc, norm_coords], axis=1)  # (N, 128 + 2)
    return Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
        edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
    )

#################################################
## 4. PyG Dataset with disk caching
#################################################
class WriterGraphDataset(Dataset):
    def __init__(self, file_list, writer_ids, cache_dir, k=K_NEIGHBORS):
        super().__init__()
        self.file_list = file_list
        self.writer_ids = writer_ids
        self.cache_dir = cache_dir
        self.k = k
        os.makedirs(cache_dir, exist_ok=True)
        # remap writer ids -> contiguous integer labels for classification loss
        unique_ids = sorted(set(writer_ids))
        self.id_to_label = {wid: i for i, wid in enumerate(unique_ids)}

    def len(self):
        return len(self.file_list)

    def get(self, idx):
        path = self.file_list[idx]
        full_filename = f'{Path(path).parent.name}-{os.path.basename(path)}'
        cache_path = os.path.join(
            self.cache_dir, os.path.basename(full_filename) + ".pt"
        )
        if os.path.exists(cache_path):
            data = torch.load(cache_path, weights_only=False)
        else:
            data = image_to_graph(path, k=self.k)
            # print(f'Data exists for image: {path}')
            if data is None:
                # fallback: single isolated node so the batch doesn't break
                # print(f'No data for image: {path}')
                data = Data(
                    x=torch.zeros((1, 130)),
                    edge_index=torch.zeros((2, 0), dtype=torch.long),
                    edge_attr=torch.zeros((0, 2)),
                )
            torch.save(data, cache_path)
        data.y = torch.tensor([self.id_to_label[self.writer_ids[idx]]], dtype=torch.long)
        data.path = path
        return data

train_dataset = WriterGraphDataset(train_files_supervised, train_writers_supervised, cache_dir="./graph_cache/train")
val_dataset   = WriterGraphDataset(val_files, val_writers, cache_dir="./graph_cache/val")
test_dataset  = WriterGraphDataset(test_files,  test_writers,  cache_dir="./graph_cache/test")

NUM_TRAIN_CLASSES = len(train_dataset.id_to_label)
print("Number of training-writer classes:", NUM_TRAIN_CLASSES)

#################################################
## 5. GNN model
#################################################
class AttentionPooling(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, x, batch):
        # x: (N, dim), batch: (N,) graph assignment
        scores = self.score(x).squeeze(-1)              # (N,)
        scores = scores - scores.max()                   # stability
        exp_scores = torch.exp(scores)
        denom = torch.zeros(batch.max() + 1, device=x.device).scatter_add_(0, batch, exp_scores) + 1e-8
        weights = exp_scores / denom[batch]
        weighted = x * weights.unsqueeze(-1)
        out = torch.zeros(batch.max() + 1, x.size(-1), device=x.device).scatter_add_(
            0, batch.unsqueeze(-1).expand_as(weighted), weighted
        )
        return out


class WriterGNN(nn.Module):
    def __init__(self, in_dim=130, hidden_dim=256, embed_dim=256, edge_dim=2, heads=4, n_layers=3):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(
                GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, edge_dim=edge_dim, dropout=0.1)
            )
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.pool = AttentionPooling(hidden_dim)
        self.proj_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        h = self.input_proj(x)
        for conv, norm in zip(self.layers, self.norms):
            h_new = conv(h, edge_index, edge_attr=edge_attr)
            h = norm(h + h_new)   # residual
            h = F.relu(h)
        pooled = self.pool(h, batch)
        embed = self.proj_head(pooled)
        embed = F.normalize(embed, p=2, dim=-1)
        return embed

#################################################
## 6. Loss: ArcFace + Triplet
#################################################
# pip install pytorch-metric-learning
from pytorch_metric_learning.losses import ArcFaceLoss
from pytorch_metric_learning.losses import TripletMarginLoss
from pytorch_metric_learning.miners import TripletMarginMiner

EMBED_DIM = 256

arcface_loss = ArcFaceLoss(num_classes=NUM_TRAIN_CLASSES, embedding_size=EMBED_DIM, margin=28.6, scale=64).to(DEVICE)
triplet_loss = TripletMarginLoss(margin=0.2)
triplet_miner = TripletMarginMiner(margin=0.2, type_of_triplets="semihard")

TRIPLET_WEIGHT = 0.5

#################################################
## 7. (Optional but recommended) Self-supervised graph-contrastive pretraining
#################################################
def augment_graph(data, drop_node_p=0.1, drop_edge_p=0.1):
    data = data.clone()
    n = data.x.size(0)
    if n > 5:
        keep_mask = torch.rand(n) > drop_node_p
        keep_idx = keep_mask.nonzero(as_tuple=True)[0]
        remap = -torch.ones(n, dtype=torch.long)
        remap[keep_idx] = torch.arange(len(keep_idx))
        edge_mask = keep_mask[data.edge_index[0]] & keep_mask[data.edge_index[1]]
        data.edge_index = remap[data.edge_index[:, edge_mask]]
        data.edge_attr = data.edge_attr[edge_mask]
        data.x = data.x[keep_idx]
    if data.edge_index.size(1) > 0:
        edge_keep = torch.rand(data.edge_index.size(1)) > drop_edge_p
        data.edge_index = data.edge_index[:, edge_keep]
        data.edge_attr = data.edge_attr[edge_keep]
    return data


def nt_xent_loss(z1, z2, temperature=0.2):
    z1, z2 = F.normalize(z1, dim=-1), F.normalize(z2, dim=-1)
    n = z1.size(0)
    reps = torch.cat([z1, z2], dim=0)
    sim = reps @ reps.t() / temperature
    sim.fill_diagonal_(-1e9)
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z1.device)
    return F.cross_entropy(sim, targets)


def pretrain_contrastive(model, dataset, epochs=20, batch_size=16, lr=1e-3):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in tqdm(loader, desc=f"Pretrain epoch {epoch+1}/{epochs}", leave=False):
            batch = batch.to(DEVICE)
            view1 = augment_graph(batch)
            view2 = augment_graph(batch)
            z1 = model(view1)
            z2 = model(view2)
            loss = nt_xent_loss(z1, z2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"[Pretrain] epoch {epoch+1}: loss={total_loss/len(loader):.4f}")
    return model

#################################################
## 8. Training loop (supervised fine-tuning)
#################################################
@torch.no_grad()
def evaluate_validation_loss(model, val_dataset, batch_size=32):
    loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    arcface_loss.eval()
    total_val_loss = 0.0
    for batch in loader:
        batch = batch.to(DEVICE)
        embeddings = model(batch)
        labels = batch.y.squeeze(-1)
        arc = arcface_loss(embeddings, labels)
        hard_pairs = triplet_miner(embeddings, labels)
        trip = triplet_loss(embeddings, labels, hard_pairs)
        loss = arc + TRIPLET_WEIGHT * trip
        total_val_loss += loss.item()
    return total_val_loss / max(len(loader), 1)


def train_supervised(model, train_dataset, val_dataset=None, epochs=40, batch_size=32, lr=3e-4):
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    params = list(model.parameters()) + list(arcface_loss.parameters())
    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(epochs):
        model.train()
        arcface_loss.train()
        total_loss, total_arc, total_trip = 0.0, 0.0, 0.0
        for batch in tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False):
            batch = batch.to(DEVICE)
            embeddings = model(batch)
            labels = batch.y.squeeze(-1)

            arc = arcface_loss(embeddings, labels)
            hard_pairs = triplet_miner(embeddings, labels)
            trip = triplet_loss(embeddings, labels, hard_pairs)

            loss = arc + TRIPLET_WEIGHT * trip
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_arc += arc.item()
            total_trip += trip.item()
        scheduler.step()
        val_loss = None
        if val_dataset is not None and len(val_dataset) > 0:
            val_loss = evaluate_validation_loss(model, val_dataset, batch_size=batch_size)
        print(f"Epoch {epoch+1}: total={total_loss/len(loader):.4f} "
              f"arcface={total_arc/len(loader):.4f} triplet={total_trip/len(loader):.4f} "
              f"val_loss={(val_loss if val_loss is not None else float('nan')):.4f}")
    return model


model = WriterGNN(in_dim=130, hidden_dim=256, embed_dim=EMBED_DIM).to(DEVICE)

# Step 1: contrastive pretraining (recommended for small datasets)
# model = pretrain_contrastive(model, train_dataset, epochs=20)

# Step 2: supervised fine-tuning
model = train_supervised(model, train_dataset, val_dataset=val_dataset, epochs=2, batch_size=64, lr=3e-3)

# TMP
# torch.save(model.state_dict(), "./gnn_model_1.pt")

#################################################
## 9. Evaluation: leave-one-image-out retrieval
#################################################
@torch.no_grad()
def compute_embeddings(model, dataset, batch_size=32):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_embeds, all_labels, all_paths = [], [], []
    for batch in tqdm(loader, desc="Embedding"):
        batch = batch.to(DEVICE)
        emb = model(batch)
        all_embeds.append(emb.cpu())
        all_labels.append(batch.y.squeeze(-1).cpu())
        all_paths.extend(batch.path)
    return torch.cat(all_embeds), torch.cat(all_labels), all_paths


def leave_one_out_retrieval(embeddings, labels):
    embeddings = F.normalize(embeddings, dim=-1)
    sims = embeddings @ embeddings.t()
    n = sims.size(0)
    sims.fill_diagonal_(-1e9)  # exclude self-match

    aps, top1_hits = [], []
    for i in range(n):
        order = torch.argsort(sims[i], descending=True)
        relevant = (labels[order] == labels[i]).numpy().astype(int)
        if relevant.sum() == 0:
            continue  # writer with a single page, no positive to retrieve
        scores = sims[i][order].numpy()
        ap = average_precision_score(relevant, scores)
        aps.append(ap)
        top1_hits.append(relevant[0])

    mAP = float(np.mean(aps))
    top1 = float(np.mean(top1_hits))
    return mAP, top1

test_embeddings, test_labels, test_paths = compute_embeddings(model, test_dataset)
mAP, top1 = leave_one_out_retrieval(test_embeddings, test_labels)
print(f"Test mAP: {mAP:.4f}")
print(f"Test Top-1 accuracy: {top1:.4f}")

#################################################
## 10. Optional: k-reciprocal re-ranking
#################################################
def k_reciprocal_rerank(embeddings, k1=20, k2=6, lambda_value=0.3):
    embeddings = F.normalize(embeddings, dim=-1).numpy()
    n = embeddings.shape[0]
    original_dist = 1 - embeddings @ embeddings.T
    original_dist = np.clip(original_dist, 0, None)

    V = np.zeros((n, n), dtype=np.float32)
    initial_rank = np.argsort(original_dist, axis=1)

    for i in range(n):
        forward_k_neigh_index = initial_rank[i, :k1 + 1]
        backward_k_neigh_index = initial_rank[forward_k_neigh_index, :k1 + 1]
        fi = np.where(backward_k_neigh_index == i)[0]
        k_reciprocal_index = forward_k_neigh_index[fi]
        weight = np.exp(-original_dist[i, k_reciprocal_index])
        V[i, k_reciprocal_index] = weight / (weight.sum() + 1e-8)

    V_qe = np.zeros_like(V)
    for i in range(n):
        V_qe[i] = np.mean(V[initial_rank[i, :k2]], axis=0)
    V = V_qe

    jaccard_dist = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        min_v = np.minimum(V[i], V)
        max_v = np.maximum(V[i], V)
        jaccard_dist[i] = 1 - min_v.sum(axis=1) / (max_v.sum(axis=1) + 1e-8)

    final_dist = jaccard_dist * (1 - lambda_value) + original_dist * lambda_value
    return final_dist


def evaluate_with_rerank(embeddings, labels, k1=20, k2=6, lambda_value=0.3):
    dist = k_reciprocal_rerank(embeddings, k1, k2, lambda_value)
    n = dist.shape[0]
    np.fill_diagonal(dist, np.inf)
    aps, top1_hits = [], []
    for i in range(n):
        order = np.argsort(dist[i])
        relevant = (labels[order] == labels[i]).numpy().astype(int)
        if relevant.sum() == 0:
            continue
        scores = -dist[i][order]  # average_precision_score wants higher = more relevant
        ap = average_precision_score(relevant, scores)
        aps.append(ap)
        top1_hits.append(relevant[0])
    return float(np.mean(aps)), float(np.mean(top1_hits))


mAP_rerank, top1_rerank = evaluate_with_rerank(test_embeddings, test_labels)
print(f"Test mAP (re-ranked): {mAP_rerank:.4f}")
print(f"Test Top-1 (re-ranked): {top1_rerank:.4f}")

#################################################
## 11. Save the model & embeddings
#################################################
os.makedirs("./checkpoints", exist_ok=True)
torch.save(model.state_dict(), "./checkpoints/writer_gnn.pt")
torch.save(
    {"embeddings": test_embeddings, "labels": test_labels, "paths": test_paths},
    "./checkpoints/test_embeddings.pt",
)
print("Saved model and embeddings to ./checkpoints/")
