import torch
import torch.nn as nn
import torch.optim as optim
# from imblearn.under_sampling import NeighbourhoodCleaningRule
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
import pandas as pd
import numpy as np


def attention_pool(seq):
    # seq: [batch, seq_len, hidden_dim]
    weights = F.softmax(seq.mean(dim=-1), dim=-1)  # [batch, seq_len]
    pooled = torch.bmm(weights.unsqueeze(1), seq)  # [batch, 1, hidden_dim]
    return pooled.squeeze(1)                       # [batch, hidden_dim]


class DualSeqMLP(nn.Module):
    def __init__(self, input_dim_aptamer=6, input_dim_protein=2560, hidden_dim=128, num_layers=6, dropout=0.3, num_classes=1):
        super(DualSeqMLP, self).__init__()
        
        self.fc_apta = nn.Linear(input_dim_aptamer, hidden_dim)
        self.fc_protein = nn.Linear(input_dim_protein, hidden_dim)

        layers = []
        layers.append(nn.Linear(hidden_dim * 2, hidden_dim))
        layers.append(nn.ReLU())

        for _ in range(num_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
        
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(hidden_dim, num_classes)  # binary classification
        # self.sigmoid = nn.Sigmoid()

    def forward(self, seq1, seq2):
        # seq1: [batch, seq_len1, input_dim_aptamer], seq2: [batch, seq_len2, input_dim_protein]
        # 处理aptamer序列作为encoder1输出
        h1 = torch.relu(self.fc_apta(seq1))  # [batch, seq_len1, hidden_dim]
        # 处理protein序列
        h2 = torch.relu(self.fc_protein(seq2))  # [batch, seq_len2, hidden_dim]
        
        # 计算mean池化以用于后续处理
        h1_mean = h1.mean(dim=1)  # [batch, hidden_dim]
        h2_mean = h2.mean(dim=1)  # [batch, hidden_dim]
        
        # 合并特征并通过MLP处理
        x = torch.cat([h1_mean, h2_mean], dim=-1)  # [batch, 2*hidden_dim]
        mlp_output = self.mlp(x)  # [batch, hidden_dim]
        
        # 最终预测输出
        out = self.out(mlp_output)
        
        # 模拟decoder输出，将mlp_output扩展维度以匹配transformer输出格式
        # 这里我们将mlp_output视为解码器输出的池化结果
        # 为了保持形状一致性，创建一个类似transformer解码器输出的结构
        # [batch, 1, hidden_dim] -> 转置为 [1, batch, hidden_dim]
        dec_out = mlp_output.unsqueeze(1).transpose(0, 1)
        
        # 返回三个值：最终预测、encoder1输出、decoder输出
        # 注意：为了与transformer模型保持一致，将h1转置为[seq_len, batch, hidden_dim]
        return out, h1.transpose(0, 1), dec_out
