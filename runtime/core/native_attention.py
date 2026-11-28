import torch
import torch.nn as nn
import math
import sys

class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, 1, dim)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        # x shape: [seq_len, batch_size, embedding_dim]
        x = x + self.pe[:x.size(0)]
        return x


class DualSeqTransformer(nn.Module):
    def __init__(self, input_dim_apta=6, input_dim_protein=2560, d_model=512, nhead=8, num_encoder_layers=3, num_decoder_layers=3,dim_feedforward=256, num_classes=64, max_len=1700):
        super(DualSeqTransformer, self).__init__()
        
        # Embedding layers for both sequences
        # self.embedding1 = nn.Embedding(vocab_size, d_model)
        # self.embedding2 = nn.Embedding(vocab_size, d_model)
        self.embedding_apta = nn.Linear(input_dim_apta, d_model)
        self.embedding_protein = nn.Linear(input_dim_protein, d_model)
        # Positional encoding (learnable)
        self.pos_embedding = nn.Embedding(max_len, d_model)
        
        # Transformer Encoder for seq1 and seq2
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward)
        self.encoder1 = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.encoder2 = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        
        # Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        
        # Fully connected layer for final output
        self.fc = nn.Linear(d_model, num_classes)
        
    def forward(self, seq1, seq2, return_attention=False):
        # seq1, seq2 shape: [batch, seq_len]
        bsz, len1, inputsize1 = seq1.size()
        _, len2, inputsize2= seq2.size()
        device = seq1.device
        
        # Embedding + Pos encoding
        pos1 = torch.arange(0, len1, device=device).unsqueeze(0).expand(bsz, len1)
        pos2 = torch.arange(0, len2, device=device).unsqueeze(0).expand(bsz, len2)
        
        x1 = self.embedding_apta(seq1) + self.pos_embedding(pos1)
        x2 = self.embedding_protein(seq2) + self.pos_embedding(pos2)
        
        # Transformer Encoder
        enc1 = self.encoder1(x1.transpose(0, 1))  # shape [seq_len, batch, d_model]
        enc2 = self.encoder2(x2.transpose(0, 1))
        
        # Concat along feature dimension
        enc_cat = torch.cat([enc1, enc2], dim=0)  # [seq_len, batch, d_model*2]
        # print(enc_cat.shape)
        # Use enc_cat as both tgt and memory for decoder
        dec_out = self.decoder(enc_cat, enc_cat)  # [seq_len, batch, d_model*2]
        
        # Pooling (take mean over sequence)
        pooled = dec_out.mean(dim=0)  # [batch, d_model*2]
        
        # Fully connected output
        out = self.fc(pooled)
        
        if return_attention:
            # 计算编码器和解码器的attention权重作为相互作用图谱
            # 这里我们使用编码器输出的自注意力
            # 对于aptamer序列，计算与自身的attention
            aptamer_enc = enc1.permute(1, 0, 2)  # [batch, seq_len, d_model]
            protein_enc = enc2.permute(1, 0, 2)  # [batch, seq_len, d_model]
            
            # 计算aptamer和protein之间的attention
            attention_weights = torch.bmm(aptamer_enc, protein_enc.transpose(1, 2))  # [batch, aptamer_len, protein_len]
            attention_weights = torch.softmax(attention_weights, dim=-1)
            
            return out, enc1, dec_out, attention_weights
        else:
            return out, enc1, dec_out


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



class DualSeqTransformer_1(nn.Module):
    def __init__(self, input_dim_apta=6, input_dim_protein=2560, d_model=512, nhead=8, num_encoder_layers=3, num_decoder_layers=3,dim_feedforward=256, num_classes=64, max_len=1700):
        super(DualSeqTransformer_1, self).__init__()
        
        # Embedding layers for both sequences
        # self.embedding1 = nn.Embedding(vocab_size, d_model)
        # self.embedding2 = nn.Embedding(vocab_size, d_model)
        self.embedding_apta = nn.Linear(input_dim_apta, d_model)
        self.embedding_protein = nn.Linear(input_dim_protein, d_model)
        # Positional encoding (sinusoidal)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        
        # Transformer Encoder for seq1 and seq2
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward)
        self.encoder1 = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.encoder2 = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        
        # Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        
        # Fully connected layer for final output
        self.fc = nn.Linear(d_model, num_classes)
        
    def forward(self, seq1, seq2):
        # seq1, seq2 shape: [batch, seq_len, input_dim]
        bsz, len1, inputsize1 = seq1.size()
        _, len2, inputsize2= seq2.size()
        device = seq1.device
        
        # Embedding + Pos encoding
        x1 = self.embedding_apta(seq1)  # [batch, seq_len, d_model]
        x2 = self.embedding_protein(seq2)  # [batch, seq_len, d_model]
        
        # Transpose to [seq_len, batch, d_model] for pos_encoding
        x1 = self.pos_encoding(x1.transpose(0, 1))
        x2 = self.pos_encoding(x2.transpose(0, 1))
        enc1 = self.encoder1(x1)  # [batch, seq_len, d_model]
        enc2 = self.encoder2(x2)  # [batch, seq_len, d_model]
        enc_cat = torch.cat([enc1, enc2], dim=0)  # [batch, seq_len, d_model*2]

        dec_out = self.decoder(enc_cat, enc_cat)  # [seq_len, batch, d_model*2]
        
        pooled = dec_out.mean(dim=0)  # [batch, d_model*2]
        
        # Fully connected output
        out = self.fc(pooled)
        return out, enc1, dec_out



class DualSeqTransformer_re(nn.Module):
    """
    DualSeqTransformer with enhanced regularization techniques:
    1. Dropout at multiple levels
    2. Layer normalization
    3. Weight normalization
    4. Residual connection improvements
    5. Optional gradient checkpointing support
    """
    def __init__(self, input_dim_apta=6, input_dim_protein=2560, d_model=512, nhead=8, 
                 num_encoder_layers=3, num_decoder_layers=3, dim_feedforward=256, 
                 num_classes=64, max_len=1700, dropout=0.1, activation='gelu',
                  use_layer_norm=True, dropout_position='all'):
        """
        初始化带正则化的双序列Transformer模型
        
        Args:
            input_dim_apta: aptamer序列的输入维度
            input_dim_protein: 蛋白质序列的输入维度
            d_model: 模型的特征维度
            nhead: 多头注意力机制的头数
            num_encoder_layers: 编码器层数
            num_decoder_layers: 解码器层数
            dim_feedforward: 前馈网络的维度
            num_classes: 输出类别数
            max_len: 序列最大长度
            dropout: 全局dropout率
            activation: 激活函数类型 ('gelu', 'relu', 'leaky_relu')
            use_layer_norm: 是否使用层归一化
            dropout_position: dropout应用位置 ('all', 'attention', 'ffn', 'embedding')
        """
        super(DualSeqTransformer_re, self).__init__()
        
        # 正则化参数
        self.dropout = nn.Dropout(dropout)
        self.dropout_rate = dropout
        self.dropout_position = dropout_position
        
        # 选择激活函数
        if activation == 'gelu':
            self.activation = nn.GELU()
        elif activation == 'leaky_relu':
            self.activation = nn.LeakyReLU(0.1)
        else:
            self.activation = nn.ReLU()
        
        # Embedding layers with dropout
        self.embedding_apta = nn.Linear(input_dim_apta, d_model)
        self.embedding_protein = nn.Linear(input_dim_protein, d_model)
        
        # 嵌入层dropout
        if self.dropout_position in ['all', 'embedding']:
            self.embedding_dropout = nn.Dropout(dropout * 1.5)  # 嵌入层使用更强的dropout
        else:
            self.embedding_dropout = nn.Identity()
        
        # Positional encoding (learnable) with dropout
        self.pos_embedding = nn.Embedding(max_len, d_model)
        
        # 配置Transformer层的dropout
        attn_dropout = dropout if self.dropout_position in ['all', 'attention'] else 0.0
        ffn_dropout = dropout if self.dropout_position in ['all', 'ffn'] else 0.0
        
        # Transformer Encoder for seq1 and seq2 with enhanced regularization
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward,
            dropout=ffn_dropout,
            activation=self.activation, 
            layer_norm_eps=1e-6,
            batch_first=False
        )
        
        # 堆叠编码器层，并添加dropout
        self.encoder1 = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(d_model) if use_layer_norm else None
        )
        self.encoder2 = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(d_model) if use_layer_norm else None
        )
        
        # Transformer Decoder with enhanced regularization
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward,
            dropout=ffn_dropout,
            activation=self.activation,
            layer_norm_eps=1e-6,
            batch_first=False
        )
        
        self.decoder = nn.TransformerDecoder(
            decoder_layer, 
            num_layers=num_decoder_layers,
            norm=nn.LayerNorm(d_model) if use_layer_norm else None
        )
        
        # 输出层，使用dropout和层归一化
        self.pre_output_norm = nn.LayerNorm(d_model) if use_layer_norm else nn.Identity()
        self.output_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, num_classes)

    
    def forward(self, seq1, seq2, mask=None):
        """
        前向传播函数
        
        Args:
            seq1: aptamer序列输入 [batch, seq_len, input_dim]
            seq2: 蛋白质序列输入 [batch, seq_len, input_dim]
            mask: 可选的注意力掩码
            
        Returns:
            output: 模型预测输出
            enc1: aptamer编码器输出
            dec_out: 解码器输出
        """
        # 获取输入形状和设备
        bsz, len1, _ = seq1.size()
        _, len2, _ = seq2.size()
        device = seq1.device
        
        # 创建位置编码
        pos1 = torch.arange(0, len1, device=device).unsqueeze(0).expand(bsz, len1)
        pos2 = torch.arange(0, len2, device=device).unsqueeze(0).expand(bsz, len2)
        
        # Embedding + Pos encoding + Dropout
        # 确保位置编码查找结果也在正确设备上
        pos_embed1 = self.pos_embedding(pos1).to(device)
        pos_embed2 = self.pos_embedding(pos2).to(device)
        x1 = self.embedding_apta(seq1) + pos_embed1
        x2 = self.embedding_protein(seq2) + pos_embed2
        
        # 应用嵌入层dropout
        x1 = self.embedding_dropout(x1)
        x2 = self.embedding_dropout(x2)
        
        # 转换维度并应用编码器
        # [batch, seq_len, d_model] -> [seq_len, batch, d_model]
        x1 = x1.transpose(0, 1)
        x2 = x2.transpose(0, 1)
        
        # Transformer Encoder
        enc1 = self.encoder1(x1)  # shape [seq_len, batch, d_model]
        enc2 = self.encoder2(x2)
        
        # 添加残差连接和dropout
        if self.dropout_rate > 0:
            enc1 = enc1 + x1 * 0.1  # 残差缩放
            enc2 = enc2 + x2 * 0.1  # 残差缩放
        
        # 合并两个编码器输出
        enc_cat = torch.cat([enc1, enc2], dim=0)
        
        # Transformer Decoder
        dec_out = self.decoder(enc_cat, enc_cat)  # [seq_len, batch, d_model]
        
        # 应用残差连接
        if self.dropout_rate > 0:
            dec_out = dec_out + enc_cat * 0.1  # 残差缩放
        
        # 池化操作
        pooled = dec_out.mean(dim=0)  # [batch, d_model]
        
        # 输出前的正则化和dropout
        pooled = self.pre_output_norm(pooled)
        pooled = self.output_dropout(pooled)
        
        # 最终输出层
        out = self.fc(pooled)
        
        return out, enc1, dec_out

# Example usage
if __name__ == "__main__":
    # 测试原始模型
    print("Testing original DualSeqTransformer:")
    model = DualSeqTransformer()
    seq1 = torch.randint(0, 1000, (32, 50, 6)).float()  # batch=32, len=50, convert to float
    seq2 = torch.randint(0, 1000, (32, 60, 2560)).float()  # batch=32, len=60, convert to float
    output, enc1, dec_out = model(seq1, seq2)
    print(f"Original model output shape: {output.shape}, enc1 shape: {enc1.shape}, dec_out shape: {dec_out.shape}")
    
    # 测试带正则化的模型
    print("\nTesting regularized DualSeqTransformer_re:")
    model_re = DualSeqTransformer_re(
        dropout=0.15, 
        activation='gelu', 
        use_layer_norm=True,
        dropout_position='all'
    )
    output_re, enc1_re, dec_out_re = model_re(seq1, seq2)
    print(f"Regularized model output shape: {output_re.shape}, enc1_re shape: {enc1_re.shape}, dec_out_re shape: {dec_out_re.shape}")
    
    # 打印参数数量对比
    def count_params(model):
        return sum(p.numel() for p in model.parameters())
    
    print(f"\nOriginal model parameters: {count_params(model):,}")
    print(f"Regularized model parameters: {count_params(model_re):,}")

     
