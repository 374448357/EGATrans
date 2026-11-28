"""Retain the historical five losses; optionally add latent-feature mixup."""
import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm
from interaction.data import seq_to_onehot
from interaction.losses import contrastive_loss
from interaction.data import length_mask, pooled_features


def train_one_epoch(args, model, dataloader, optimizer, criterion, scheduler,
                    augmenters, device, loss_balancer):
    assert args.loss == 'BCE'
    model.train()
    total_loss = 0.0
    for protein, sequences, protein_codes, labels in tqdm(dataloader, desc='Training', leave=False):
        protein = protein.to(device)
        labels = labels.float().unsqueeze(1).to(device)
        pmask = protein_codes.eq(0).to(device)

        def forward(seqs):
            a = seq_to_onehot(seqs).to(device)
            amask = length_mask([len(s) for s in seqs], a.shape[1], device)
            out, enc, fused = model(a, protein, apta_padding_mask=amask, protein_padding_mask=pmask)
            return out, enc, fused, amask

        output, enc, fused, amask = forward(sequences)
        loss_sup = criterion(output, labels)
        weak, weak_enc, _, _ = forward(augmenters.weak_augment(sequences))
        loss_weak = criterion(weak, labels)
        strong, strong_enc, _, _ = forward(augmenters.strong_augment(sequences))
        loss_strong = criterion(strong, labels)
        negative, neg_enc, _, _ = forward(augmenters.negative_augment(sequences))
        consistency = F.mse_loss(torch.sigmoid(weak), torch.sigmoid(strong))
        distance = F.mse_loss(torch.sigmoid(output), torch.sigmoid(negative), reduction='none').mean(1)
        loss_negative = torch.clamp(0.3 - distance, min=0).mean()
        # Match the historical execution; this term was computed but not optimized.
        unused_contrast = contrastive_loss(enc, [weak_enc, strong_enc], [neg_enc], temperature=0.07)
        loss = loss_balancer([loss_sup, loss_weak, loss_strong, consistency, loss_negative])
        mix_weight = model.options.get('classification_mixup_weight', 0.0)
        if mix_weight:
            z = pooled_features(fused, amask if model.use_padding_mask else None)
            alpha = model.options['classification_mixup_alpha']
            lam = float(np.random.beta(alpha, alpha))
            perm = torch.randperm(len(labels), device=device)
            logits = model.fc(lam * z + (1 - lam) * z[perm])
            targets = lam * labels + (1 - lam) * labels[perm]
            loss = loss + mix_weight * F.binary_cross_entropy_with_logits(logits, targets)
        assert torch.isfinite(loss)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)
