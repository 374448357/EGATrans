"""EG-ATrans network; parameter names and numerical operations are preserved."""
import torch
from torch import nn
import torch.nn.init as init
from interaction import utils as c
from interaction.data import pooled_features

def init_weights(model):
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                init.constant_(module.bias, 0)
        elif isinstance(module, torch.nn.Linear):
            init.xavier_normal_(module.weight)
            if module.bias is not None:
                init.constant_(module.bias, 0)
        elif isinstance(module, torch.nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)

class DualSeqAttentionDecoder(nn.Module):
    def __init__(self, input_dim_apta=6, input_dim_protein=2560, d_model=512, nhead=8, num_encoder_layers=3, dim_feedforward=256, num_classes=64, max_len=1700):
        super(DualSeqAttentionDecoder, self).__init__()

        self.embedding_apta = nn.Linear(input_dim_apta, d_model)
        self.embedding_protein = nn.Linear(input_dim_protein, d_model)
        self.pos_embedding = nn.Embedding(max_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward)
        self.encoder1 = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.encoder2 = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        self.cross_attention = nn.MultiheadAttention(d_model, nhead, batch_first=False)
        self.layer_norm = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model)
        )
        self.final_layer_norm = nn.LayerNorm(d_model)

        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, seq1, seq2, return_attention=False):
        bsz, len1, inputsize1 = seq1.size()
        _, len2, inputsize2 = seq2.size()
        device = seq1.device

        pos1 = torch.arange(0, len1, device=device).unsqueeze(0).expand(bsz, len1)
        pos2 = torch.arange(0, len2, device=device).unsqueeze(0).expand(bsz, len2)

        x1 = self.embedding_apta(seq1) + self.pos_embedding(pos1)
        x2 = self.embedding_protein(seq2) + self.pos_embedding(pos2)

        enc1 = self.encoder1(x1.transpose(0, 1))
        enc2 = self.encoder2(x2.transpose(0, 1))

        attn_output, attention_weights = self.cross_attention(
            query=enc1,
            key=enc2,
            value=enc2
        )

        attn_output = self.layer_norm(attn_output + enc1)
        ff_output = self.feed_forward(attn_output)
        dec_out = self.final_layer_norm(ff_output + attn_output)

        pooled = dec_out.mean(dim=0)
        out = self.fc(pooled)

        if return_attention:
            return out, enc1, dec_out, attention_weights
        else:
            return out, enc1, dec_out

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

def backbone(options=None):
    model=DiagnosticAttentionDecoder(d_model=256,nhead=8,num_encoder_layers=3,dim_feedforward=256,num_classes=1,max_len=1700)
    init_weights(model)
    model.configure(options)
    assert sum(p.numel() for p in model.parameters())==3863297
    return model

def transfer(model,path):
    fresh={k:v.detach().clone() for k,v in model.fc.state_dict().items()}
    saved=torch.load(path,map_location='cpu',weights_only=False)['model']
    shared={k[len('shared.'):]:v for k,v in saved.items() if k.startswith('shared.')}
    model.load_state_dict(shared,strict=True)
    model.fc.load_state_dict(fresh,strict=True)
    assert all(torch.equal(v.cpu(),shared[k]) for k,v in model.state_dict().items() if not k.startswith('fc.'))
    return dict(source=str(path),source_sha256=c.sha(path),strict_shared_transfer=True,
        both_energy_heads_discarded=True,task_head_sha256=c.digest_state(model.fc.state_dict()))
