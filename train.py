"""Three-phase curriculum operating on batches of pre-extracted rPPG sessions."""

import torch
from entmax import entmax_bisect
from torch import nn
from torch.nn import functional as F

from model import ClassificationHead

PHASE_STARTS = (0, 15, 30)
PHASE_LENGTHS = (15, 15, 20)
LEARNING_RATES = (3e-4, 2e-4, 1e-4)
WEIGHT_DECAYS = (1e-4, 5e-4, 5e-4)


def supervised_contrastive_loss(projections, labels, temperature=0.1):
    projections = F.normalize(projections, dim=-1)
    logits = projections @ projections.T / temperature
    off_diagonal = ~torch.eye(labels.numel(), device=labels.device, dtype=torch.bool)
    positives = off_diagonal & (labels.unsqueeze(0) == labels.unsqueeze(1))
    valid = positives.any(dim=1)
    if not valid.any():
        return projections.sum() * 0.0

    logits = logits[valid]
    positives = positives[valid]
    log_denominator = logits.masked_fill(~off_diagonal[valid], -torch.inf).logsumexp(dim=1)
    log_numerator = logits.masked_fill(~positives, 0.0).sum(dim=1) / positives.sum(dim=1)
    return (log_denominator - log_numerator).mean()


def chunk_attention(scores, epoch):
    if epoch < 20:
        alpha = 1.0 + 0.3 * (epoch - 15) / 5
        top_k_ratio = 0.60 - 0.10 * (epoch - 15) / 5
    elif epoch < 25:
        alpha = 1.3 + 0.3 * (epoch - 20) / 5
        top_k_ratio = 0.50 - 0.20 * (epoch - 20) / 5
    else:
        alpha, top_k_ratio = 1.7, 0.30

    soft_weights = (
        scores.softmax(dim=0) if alpha == 1.0 else entmax_bisect(scores, alpha=alpha, dim=0)
    )
    count = min(scores.numel(), max(6, int(scores.numel() * top_k_ratio)))
    selected = torch.topk(scores, count).indices
    hard_weights = torch.zeros_like(scores).scatter_(0, selected, 1.0 / count)
    return hard_weights + (soft_weights - soft_weights.detach())


def batch_loss(model, projection, chunk_classifier, sessions, labels, *, epoch, temperature):
    phase = 0 if epoch < 15 else 1 if epoch < 30 else 2
    projections, chunk_labels = [], []
    losses, entropies = [], []
    target_std = 0.8 if epoch < 12 else 1.2
    for chunks, label in zip(sessions, labels, strict=True):
        embeddings = model.encode_chunks(chunks)
        scores = model.attn_scorer(embeddings, target_std=target_std)
        if phase == 0:
            log_attention = (scores / temperature).log_softmax(dim=0)
            attention = log_attention.exp()
            projections.append(projection(embeddings * attention.unsqueeze(-1)))
            chunk_labels.append(label.expand(len(attention)))
            entropies.append(-(attention * log_attention).sum())
        elif phase == 1:
            attention = chunk_attention(scores, epoch)
            ce = F.cross_entropy(
                chunk_classifier(embeddings), label.expand(len(scores)), reduction="none",
            )
            focal_loss = 0.5 * (1.0 - (-ce).exp()).square() * ce
            loss = (attention * focal_loss).sum()
            if epoch >= 25:
                pooled, _ = model.pooling(embeddings, scores, alpha=1.7)
                loss = loss + (0.1 * (epoch - 25)) * F.cross_entropy(model.classifier(pooled), label)
            chunk_weight = min(1.0, 0.5 + 0.1 * (epoch - 15))
            losses.append(chunk_weight * loss)
        else:
            alpha = 1.7 + 0.3 * (epoch - 30) / 19
            pooled, _ = model.pooling(embeddings, scores, alpha=alpha)
            losses.append(F.cross_entropy(model.classifier(pooled), label))

    if phase == 0:
        entropy = torch.stack(entropies).mean()
        contrastive = supervised_contrastive_loss(torch.cat(projections), torch.cat(chunk_labels))
        # Minimizing negative entropy encourages broad coverage in Phase 0.
        return max(0.4, 1.0 - 0.04 * epoch) * contrastive - 0.1 * entropy, entropy.detach()
    return torch.stack(losses).mean(), None


def fit(model, batches, *, epochs=50):
    """Fit in place and return mean training loss per epoch.

    ``batches`` is a re-iterable collection of (sessions, labels) pairs. Sessions
    can contain different numbers of chunks. Each chunk has 128 rPPG samples.
    """
    if not 1 <= epochs <= sum(PHASE_LENGTHS):
        raise ValueError("epochs must be between 1 and 50.")
    parameter = next(model.parameters())
    embedding_dim = model.classifier.classifier[1].in_features
    classes = model.classifier.classifier[-1].out_features
    projection = nn.Sequential(nn.Linear(embedding_dim, 128), nn.GELU()).to(parameter.device, parameter.dtype)
    chunk_classifier = ClassificationHead(embedding_dim, classes).to(parameter.device, parameter.dtype)
    temperature = 1.2
    history = []
    modules = (model.mtde, model.attn_scorer, projection, chunk_classifier, model.pooling, model.classifier)

    model.train()
    for epoch in range(epochs):
        phase = 0 if epoch < 15 else 1 if epoch < 30 else 2
        if epoch == PHASE_STARTS[2]:
            model.classifier.load_state_dict(chunk_classifier.state_dict())
        enabled = (True, True, phase == 0, phase == 1, epoch >= 25, phase == 2)
        for module, trainable in zip(modules, enabled, strict=True):
            module.requires_grad_(trainable)

        if epoch in (*PHASE_STARTS, 25):
            lr = LEARNING_RATES[phase]
            groups = [
                {
                    "params": module.parameters(),
                    "lr": lr * (0.5 if phase == 2 and module is model.attn_scorer else 1.0),
                }
                for module, trainable in zip(modules, enabled, strict=True) if trainable
            ]
            optimizer = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAYS[phase])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=5 if epoch == 25 else PHASE_LENGTHS[phase], eta_min=1e-6,
            )

        losses, entropies = [], []
        for sessions, labels in batches:
            sessions = [session.to(parameter.device, parameter.dtype) for session in sessions]
            labels = torch.as_tensor(labels, dtype=torch.long, device=parameter.device)
            if labels.shape != (len(sessions),) or not sessions:
                raise ValueError("Each nonempty batch needs one class label per session.")
            optimizer.zero_grad(set_to_none=True)
            loss, entropy = batch_loss(
                model, projection, chunk_classifier, sessions, labels,
                epoch=epoch, temperature=temperature,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}.")
            loss.backward()
            optimizer.step()
            losses.append(loss.detach().item())
            if entropy is not None:
                entropies.append(entropy.item())
        if not losses:
            raise ValueError("batches must yield at least one batch per epoch.")
        scheduler.step()
        if entropies:
            temperature = max(0.7, min(1.2, 2.5 - sum(entropies) / len(entropies)))
        history.append(sum(losses) / len(losses))
    return history
