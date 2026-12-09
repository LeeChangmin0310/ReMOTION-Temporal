"""Session-level emotion decoding from pre-extracted rPPG chunks."""

import torch
from entmax import entmax_bisect
from torch import nn
from torch.nn import functional as F

CHUNK_SAMPLES = 128
EMBEDDING_DIM = 256


class TemporalSoftmaxPool(nn.Module):
    """Pool over samples inside a chunk, using temporal softmax."""

    def __init__(self, channels):
        super().__init__()
        self.attn = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, x):
        weights = self.attn(x).softmax(dim=-1)
        return (x * weights).sum(dim=-1)


def temporal_branch(in_channels, out_channels, kernel_size, dilation):
    return nn.Sequential(
        nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=(kernel_size - 1) * dilation // 2, dilation=dilation,
        ),
        nn.GELU(),
        nn.MaxPool1d(2),
    )


class MultiScaleTemporalBlock(nn.Module):
    def __init__(self, channels, embedding_dim, dropout):
        super().__init__()
        self.br_short = temporal_branch(channels, 16, 3, 1)
        self.br_mid = temporal_branch(channels, 24, 5, 15)
        self.br_long = temporal_branch(channels, 32, 3, 60)
        self.norm = nn.GroupNorm(8, 72)
        self.drop = nn.Dropout(dropout)
        self.pool = TemporalSoftmaxPool(72)
        self.proj = nn.Linear(72, embedding_dim)

    def forward(self, x):
        features = torch.cat((self.br_short(x), self.br_mid(x), self.br_long(x)), dim=1)
        return F.gelu(self.proj(self.pool(self.drop(self.norm(features)))))


def initialize_weights(module):
    if isinstance(module, (nn.Conv1d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class MTDE(nn.Module):
    def __init__(self, embedding_dim=EMBEDDING_DIM):
        super().__init__()
        dropout = 0.1
        self.stem = nn.Sequential(
            nn.Conv1d(1, 24, kernel_size=5, padding=2),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv1d(24, 24, kernel_size=3, padding=1, stride=2),
            nn.Dropout(dropout),
        )
        self.mstb = MultiScaleTemporalBlock(24, embedding_dim, dropout)
        self.apply(initialize_weights)

    def forward(self, chunks):
        return self.mstb(self.stem(chunks.unsqueeze(1)))


class AttnScorer(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Linear(embedding_dim // 2, 1),
        )
        self.register_buffer("running_score_std", torch.tensor(1.0))

    def forward(self, embeddings, *, target_std=1.2):
        scores = self.scorer(embeddings).squeeze(-1)
        scores = scores - scores.mean()
        if self.training and scores.numel() > 1:
            self.running_score_std.lerp_(scores.detach().std(), 0.1)
        scale = target_std / (self.running_score_std.item() + 1e-4)
        return scores * max(0.5, min(2.0, scale))


class GatedPooling(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(embedding_dim, embedding_dim), nn.Sigmoid())

    def forward(self, embeddings, scores, *, alpha=2.0):
        weights = entmax_bisect(scores, alpha=alpha, dim=0)
        pooled = (weights.unsqueeze(-1) * self.gate(embeddings) * embeddings).sum(dim=0)
        return pooled, weights


class ClassificationHead(nn.Module):
    def __init__(self, embedding_dim, num_classes):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
        self.apply(initialize_weights)

    def forward(self, features):
        return self.classifier(features)


class ReMOTION(nn.Module):
    def __init__(self, embedding_dim=EMBEDDING_DIM, num_classes=2):
        super().__init__()
        self.mtde = MTDE(embedding_dim)
        self.attn_scorer = AttnScorer(embedding_dim)
        self.pooling = GatedPooling(embedding_dim)
        self.classifier = ClassificationHead(embedding_dim, num_classes)

    def encode_chunks(self, chunks):
        """Encode a single session shaped (number of chunks, 128 samples)."""
        if chunks.ndim != 2 or chunks.shape[1] != CHUNK_SAMPLES or not chunks.shape[0]:
            raise ValueError("Expected at least one rPPG chunk shaped (N, 128).")
        if not torch.isfinite(chunks).all():
            raise ValueError("rPPG samples must be finite.")
        mean = chunks.mean(dim=1, keepdim=True)
        std = chunks.std(dim=1, keepdim=True)
        return self.mtde((chunks - mean) / (std + 1e-6))

    def forward(self, chunks):
        embeddings = self.encode_chunks(chunks)
        scores = self.attn_scorer(embeddings)
        pooled, attention = self.pooling(embeddings, scores)
        return self.classifier(pooled), attention
