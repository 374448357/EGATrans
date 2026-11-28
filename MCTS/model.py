"""Historical screening model, NOT the current masked layer33 backbone."""
import torch
import torch.nn as nn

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
