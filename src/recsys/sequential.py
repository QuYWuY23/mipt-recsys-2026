from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from .data import metrics, top_indices, write_json
from .retrieval import Source


class SequenceDataset(Dataset):
    """One reproducibly sampled prefix/window per user per epoch.

    Right padding avoids fully masked attention queries before the first item.
    Repeats stay in the context. Loss targets are first occurrences in the FULL
    prefix, including events preceding a truncated window.
    """
    def __init__(self, history, max_length, seed=42, shuffle=False, last_target_only=False):
        self.history, self.max_length, self.seed = history, max_length, seed
        self.shuffle, self.epoch = shuffle, 0
        self.last_target_only = last_target_only or shuffle
        self.positions = np.flatnonzero(np.diff(history.ptr) >= 2)
        self.novel = np.zeros(len(history.items), dtype=bool)
        for position in self.positions:
            lo, hi = history.ptr[position:position + 2]
            _, first = np.unique(history.items[lo:hi], return_index=True)
            self.novel[lo + first] = True

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, index):
        position = self.positions[index]
        lo, hi = self.history.ptr[position:position + 2]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, int(position)]))
        # Always include a usable novel target; users with only repeat likes are ignored by loss.
        novel_targets = np.flatnonzero(self.novel[lo + 1:hi]) + lo + 1
        end = int(rng.choice(novel_targets)) + 1 if len(novel_targets) else hi
        start = max(lo, end - 1 - self.max_length)
        inputs = self.history.items[start:end - 1].copy() + 1
        targets = self.history.items[start + 1:end].copy()
        valid = self.novel[start + 1:end]
        if self.shuffle:
            # Training ablation: shuffle context, preserve aligned target positions.
            inputs = inputs[rng.permutation(len(inputs))]
        x = np.zeros(self.max_length, dtype=np.int64)
        y = np.full(self.max_length, -100, dtype=np.int64)
        x[:len(inputs)] = inputs
        y[:len(targets)] = np.where(valid, targets, -100)
        if self.last_target_only:
            y[:len(targets) - 1] = -100
        return torch.from_numpy(x), torch.from_numpy(y)


class SASRec(nn.Module):
    def __init__(self, catalog, config, features="id"):
        super().__init__()
        self.config, self.features = dict(config), features
        dim = config["dimension"]
        self.item = nn.Embedding(len(catalog.ids) + 1, dim, padding_idx=0)
        self.position = nn.Embedding(config["max_length"], dim)
        self.dropout = nn.Dropout(config["dropout"])
        self.register_buffer("artist_codes", torch.from_numpy(np.r_[0, catalog.artist + 1]).long())
        self.register_buffer("album_codes", torch.from_numpy(np.r_[0, catalog.album + 1]).long())
        self.register_buffer("audio", torch.from_numpy(np.vstack([np.zeros((1, catalog.audio.shape[1]), dtype=np.float32), catalog.audio])))
        if "metadata" in features:
            self.artist = nn.Embedding(int(catalog.artist.max()) + 2, dim, padding_idx=0)
            self.album = nn.Embedding(int(catalog.album.max()) + 2, dim, padding_idx=0)
            for embedding in [self.artist, self.album]:
                nn.init.normal_(embedding.weight, std=0.02)
                with torch.no_grad():
                    embedding.weight[0].zero_()
        if "audio" in features:
            self.audio_projection = nn.Linear(catalog.audio.shape[1], dim, bias=False)
        layer = nn.TransformerEncoderLayer(dim, config["heads"], dim_feedforward=dim * 4,
                    dropout=config["dropout"], activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, config["blocks"], enable_nested_tensor=False)
        # TransformerEncoder clones the first layer; reset each copy independently.
        for block in self.encoder.layers:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            nn.init.xavier_uniform_(block.self_attn.out_proj.weight)
            nn.init.xavier_uniform_(block.linear1.weight)
            nn.init.xavier_uniform_(block.linear2.weight)
        self.norm = nn.LayerNorm(dim)
        nn.init.normal_(self.item.weight, std=0.02)
        nn.init.normal_(self.position.weight, std=0.02)
        with torch.no_grad():
            self.item.weight[0].zero_()

    def vectors(self, ids, input_dropout=False):
        result = self.item(ids)
        if self.features != "id" and input_dropout and self.training:
            keep = torch.rand(ids.shape, device=ids.device) >= self.config["id_dropout"]
            result = result * keep[..., None]
        if "metadata" in self.features:
            result = result + self.artist(self.artist_codes[ids]) + self.album(self.album_codes[ids])
        if "audio" in self.features:
            result = result + self.audio_projection(self.audio[ids])
        return result * (ids != 0)[..., None]

    def forward(self, tokens):
        length = tokens.shape[1]
        positions = torch.arange(length, device=tokens.device)
        hidden = self.vectors(tokens, input_dropout=True) * self.config["dimension"] ** 0.5
        hidden = self.dropout(hidden + self.position(positions)[None])
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=tokens.device), diagonal=1)
        padding = tokens == 0
        # Empty histories produce zero states, without an all-masked attention row.
        padding = padding.clone()
        padding[padding.all(dim=1), 0] = False
        hidden = self.encoder(hidden, mask=mask, src_key_padding_mask=padding)
        return self.norm(hidden) * (tokens != 0)[..., None]

    def output_vectors(self):
        return self.vectors(torch.arange(1, self.item.num_embeddings, device=self.item.weight.device))

    def loss(self, tokens, targets):
        states = self(tokens)
        valid = targets != -100
        if not valid.any():
            return states.sum() * 0
        # Full CE over ALL catalog items. No sampled-negative metric or loss.
        logits = states[valid] @ self.output_vectors().T
        return nn.functional.cross_entropy(logits, targets[valid])


def encode_histories(history, users, max_length, shuffle=False, seed=42):
    positions = history.positions(users)
    tokens = np.zeros((len(users), max_length), dtype=np.int64)
    lengths = np.zeros(len(users), dtype=np.int64)
    rng = np.random.default_rng(seed)
    for row, position in enumerate(positions):
        items, _ = history.sequence(position)
        items = items[-max_length:].copy()
        if shuffle:
            rng.shuffle(items)
        tokens[row, :len(items)] = items + 1
        lengths[row] = len(items)
    return tokens, lengths


@torch.no_grad()
def predict(model, history, users, device, k=10, shuffle=False, directory=None, truth=None, deadline=None):
    model.eval()
    tokens, lengths = encode_histories(history, users, model.config["max_length"], shuffle, model.config["seed"])
    depth = min(k, len(history.catalog.ids) - max(np.diff(history.x.indptr)))
    if directory:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        ids = np.lib.format.open_memmap(directory / "ids.npy", mode="w+", dtype=np.int32, shape=(len(users), depth))
        scores_out = np.lib.format.open_memmap(directory / "scores.npy", mode="w+", dtype=np.float32, shape=ids.shape)
    else:
        ids = np.empty((len(users), depth), dtype=np.int32)
    bank = model.output_vectors()
    for start in range(0, len(users), model.config["batch_size"]):
        if deadline and time.perf_counter() > deadline:
            raise TimeoutError("SASRec prediction budget exhausted")
        end = min(start + model.config["batch_size"], len(users))
        x = torch.from_numpy(tokens[start:end]).to(device)
        lens = lengths[start:end]
        known = lens > 0
        scores = np.broadcast_to(history.popularity, (end - start, len(history.catalog.ids))).copy()
        if known.any():
            valid_rows = torch.from_numpy(np.flatnonzero(known)).to(device)
            states = model(x[valid_rows])
            last = torch.from_numpy(lens[known] - 1).to(device)
            states = states[torch.arange(len(last), device=device), last]
            scores[known] = (states @ bank.T).float().cpu().numpy()
        history.mask_seen(scores, history.positions(users[start:end]))
        for row in range(end - start):
            keep = top_indices(scores[row], history.catalog.ids, depth)
            ids[start + row] = keep
            if directory:
                scores_out[start + row] = scores[row, keep]
    result = np.asarray(ids).copy() if directory is None else ids
    if directory:
        ids.flush()
        scores_out.flush()
        info = {"name": "sasrec", "features": model.features, "users": len(users), "depth": depth,
                "max_history_timestamp": history.now, "shuffle_context": shuffle}
        if truth is not None:
            info.update(metrics(history.catalog.ids[ids[:, :10]], truth))
        write_json(directory / "metadata.json", info)
        np.save(directory / "users.npy", users)
        np.save(directory / "catalog.npy", history.catalog.ids)
        return Source(directory)
    return result


def checkpoint(path, model, config, catalog, epoch, cutoff, fingerprints):
    torch.save({"state_dict": model.state_dict(), "config": config, "features": model.features,
                "item_ids": catalog.ids.tolist(), "epoch": epoch, "training_cutoff": cutoff,
                "data_sha256": fingerprints}, path)


def train(model, dataset, history, users, truth, device, config, out, cutoff, fingerprints,
          fixed_epochs=None, deadline=None):
    from torch.utils.data import DataLoader
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    generator = torch.Generator().manual_seed(config["seed"])
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True, generator=generator, num_workers=0)
    best, best_epoch, stale = -1., 0, 0
    history_log = []
    for epoch in range(1, (fixed_epochs or config["max_epochs"]) + 1):
        dataset.epoch = epoch
        model.train()
        total, count = 0., 0
        tick = time.perf_counter()
        for x, y in loader:
            if deadline and time.perf_counter() > deadline:
                raise TimeoutError("SASRec training budget exhausted; partial results retained")
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(x, y)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite SASRec loss")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                model.item.weight[0].zero_()
            valid = int((y != -100).sum())
            total += loss.item() * valid
            count += valid
        record = {"epoch": epoch, "loss": total / max(count, 1), "valid_targets": count,
                  "seconds": time.perf_counter() - tick}
        if truth is not None and (fixed_epochs is None or epoch == fixed_epochs):
            ids = predict(model, history, users, device, truth=truth, deadline=deadline)
            record.update(metrics(history.catalog.ids[ids], truth))
        score = float(epoch) if fixed_epochs is not None else record["ndcg10"]
        if score > best:
            best, best_epoch, stale = score, epoch, 0
            checkpoint(out / "best.pt", model, config, history.catalog, epoch, cutoff, fingerprints)
        else:
            stale += 1
        history_log.append(record)
        with (out / "training.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print("SASREC", json.dumps(record), flush=True)
        if fixed_epochs is None and stale >= config["patience"]:
            break
    saved = torch.load(out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    return best_epoch, history_log
