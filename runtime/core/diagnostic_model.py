"""Weight-compatible downstream diagnostics; padding validity is explicit."""
import torch
from torch import nn
from native_attention import DualSeqAttentionDecoder


def length_mask(lengths, width, device):
    lengths = torch.as_tensor(lengths, device=device)
    assert lengths.ndim == 1 and bool(((lengths > 0) & (lengths <= width)).all())
    return torch.arange(width, device=device)[None, :] >= lengths[:, None]


def batch_tensors(features, rows):
    protein, aptamer = features.tensors(rows)
    amask = length_mask(rows.Sequence.str.len().tolist(), aptamer.shape[1], aptamer.device)
    lengths = [len(features.protein(key)) for key in rows.embedding_key]
    pmask = length_mask(lengths, protein.shape[1], protein.device)
    return protein, aptamer, amask, pmask


def pooled_features(fused, mask=None):
    if mask is None:
        return fused.mean(dim=0)
    valid = (~mask).transpose(0, 1).unsqueeze(-1).to(fused.dtype)
    return (fused * valid).sum(dim=0) / valid.sum(dim=0).clamp_min(1)


def mixed_mask(mask, permutation, lam):
    if lam == 1:
        return mask
    if lam == 0:
        return mask[permutation]
    return mask & mask[permutation]


class DiagnosticAttentionDecoder(DualSeqAttentionDecoder):
    def configure(self, options=None):
        self.options = dict(options or {})
        self.use_padding_mask = self.options.get('padding_mask', False)
        p = self.options.get('encoder_dropout')
        if p is not None:
            for encoder in [self.encoder1, self.encoder2]:
                for layer in encoder.modules():
                    if isinstance(layer, nn.Dropout):
                        layer.p = p
                    elif isinstance(layer, nn.MultiheadAttention):
                        layer.dropout = p
        return self

    def forward(self, seq1, seq2, return_attention=False,
                apta_padding_mask=None, protein_padding_mask=None):
        if not getattr(self, 'use_padding_mask', False):
            return super().forward(seq1, seq2, return_attention)
        for x, mask in [(seq1, apta_padding_mask), (seq2, protein_padding_mask)]:
            assert mask is not None and mask.dtype == torch.bool
            assert tuple(mask.shape) == tuple(x.shape[:2])
            assert bool((~mask).any(dim=1).all()), 'Empty sequence is not supported'
        pos1 = torch.arange(seq1.shape[1], device=seq1.device)
        pos2 = torch.arange(seq2.shape[1], device=seq2.device)
        x1 = self.embedding_apta(seq1) + self.pos_embedding(pos1)[None, :, :]
        x2 = self.embedding_protein(seq2) + self.pos_embedding(pos2)[None, :, :]
        enc1 = self.encoder1(x1.transpose(0, 1), src_key_padding_mask=apta_padding_mask)
        enc2 = self.encoder2(x2.transpose(0, 1), src_key_padding_mask=protein_padding_mask)
        attn, weights = self.cross_attention(enc1, enc2, enc2,
                                            key_padding_mask=protein_padding_mask)
        attn = self.layer_norm(attn + enc1)
        fused = self.final_layer_norm(self.feed_forward(attn) + attn)
        out = self.fc(pooled_features(fused, apta_padding_mask))
        if return_attention:
            return out, enc1, fused, weights
        return out, enc1, fused
