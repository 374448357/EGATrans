import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from transformers import ResNetModel

import metrics
from torchvision.models import resnet101, resnet18, resnet34, resnet50, resnet152

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import metrics

Aptamer_seq_Len = 6
Protein_embedding_size = 2560
smiles_embedding_size = 64

class DilatedConv(nn.Module):     # Dilated Convolution
    def __init__(self, nIn, nOut, kSize, stride=1, d=1):
        super().__init__()
        padding = int((kSize - 1) / 2) * d
        self.conv = nn.Conv1d(nIn, nOut, kSize, stride=stride, padding=padding, bias=False, dilation=d)

    def forward(self, input):
        output = self.conv(input)
        return output

class Squeeze(nn.Module):   #Dimention Module
    def forward(self, input: torch.Tensor):
        return input.squeeze()

class DilatedConvBlockA(nn.Module):
    def __init__(self, nIn, nOut, add=True):
        super().__init__()
        n = int(nOut / 5)
        n1 = nOut - 4 * n
        self.c1 = nn.Conv1d(nIn, n, 1, padding=0)  # Down Dimention
        self.br1 = nn.Sequential(nn.BatchNorm1d(n), nn.PReLU())
        self.d1 = DilatedConv(n, n1, 3, 1, 1)    # Dilated scale:1(2^0)
        self.d2 = DilatedConv(n, n, 3, 1, 2)     # Dilated scale:2(2^1)
        self.d4 = DilatedConv(n, n, 3, 1, 4)     # Dilated scale:4(2^2)
        self.d8 = DilatedConv(n, n, 3, 1, 8)     # Dilated scale:8(2^3)
        self.d16 = DilatedConv(n, n, 3, 1, 16)   # Dilated scale:16(2^4)
        self.br2 = nn.Sequential(nn.BatchNorm1d(nOut), nn.PReLU())

        if nIn != nOut:
            add = False
        self.add = add

    def forward(self, input):
        output1 = self.c1(input)
        output1 = self.br1(output1)

        d1 = self.d1(output1)
        d2 = self.d2(output1)
        d4 = self.d4(output1)
        d8 = self.d8(output1)
        d16 = self.d16(output1)

        add1 = d2
        add2 = add1 + d4
        add3 = add2 + d8
        add4 = add3 + d16

        combine = torch.cat([d1, add1, add2, add3, add4], 1)

        if self.add:
            combine = input + combine
        output = self.br2(combine)
        return output

class DilatedConvBlockB(nn.Module):
    def __init__(self, nIn, nOut, add=True):
        super().__init__()
        n = int(nOut / 4)
        n1 = nOut - 3 * n
        self.c1 = nn.Conv1d(nIn, n, 1, padding=0)
        self.br1 = nn.Sequential(nn.BatchNorm1d(n), nn.PReLU())
        self.d1 = DilatedConv(n, n1, 3, 1, 1)  # Dilated scale:1(2^0)
        self.d2 = DilatedConv(n, n, 3, 1, 2)   # Dilated scale:2(2^1)
        self.d4 = DilatedConv(n, n, 3, 1, 4)   # Dilated scale:4(2^2)
        self.d8 = DilatedConv(n, n, 3, 1, 8)   # Dilated scale:8(2^3)
        self.br2 = nn.Sequential(nn.BatchNorm1d(nOut), nn.PReLU())

        if nIn != nOut:
            add = False
        self.add = add

    def forward(self, input):

        output1 = self.c1(input)
        output1 = self.br1(output1)
        d1 = self.d1(output1)
        d2 = self.d2(output1)
        d4 = self.d4(output1)
        d8 = self.d8(output1)

        add1 = d2
        add2 = add1 + d4
        add3 = add2 + d8

        combine = torch.cat([d1, add1, add2, add3], 1)

        if self.add:
            combine = input + combine
        output = self.br2(combine)
        return output


class FeedForwardNetwork(nn.Module):
    def __init__(self, hidden_size, ffn_size):
        super(FeedForwardNetwork, self).__init__()

        self.layer1 = nn.Linear(hidden_size, ffn_size)
        #        self.gelu = GELU()
        self.gelu = nn.ReLU(inplace=True)
        self.layer2 = nn.Linear(ffn_size, hidden_size)

    def forward(self, x):
        x = self.layer1(x)
        x = self.gelu(x)
        x = self.layer2(x)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size, attention_dropout_rate, num_heads):
        super(MultiHeadAttention, self).__init__()

        self.num_heads = num_heads

        self.att_size = att_size = hidden_size // num_heads
        self.scale = att_size ** -0.5

        self.linear_q = nn.Linear(hidden_size, num_heads * att_size)
        self.linear_k = nn.Linear(hidden_size, num_heads * att_size)
        self.linear_v = nn.Linear(hidden_size, num_heads * att_size)
        self.att_dropout = nn.Dropout(attention_dropout_rate)

        self.output_layer = nn.Linear(num_heads * att_size, hidden_size)

    def forward(self, q, k, v, attn_bias=None):
        orig_q_size = q.size()

        d_k = self.att_size
        d_v = self.att_size
        batch_size = q.size(0)

        q = self.linear_q(q).view(batch_size, -1, self.num_heads, d_k)
        k = self.linear_k(k).view(batch_size, -1, self.num_heads, d_k)
        v = self.linear_v(v).view(batch_size, -1, self.num_heads, d_v)

        q = q.transpose(1, 2)  # [b, h, q_len, d_k]
        v = v.transpose(1, 2)  # [b, h, v_len, d_v]
        k = k.transpose(1, 2).transpose(2, 3)  # [b, h, d_k, k_len]

        # Scaled Dot-Product Attention.
        # Attention(Q, K, V) = softmax((QK^T)/sqrt(d_k))V
        q = q * self.scale
        x = torch.matmul(q, k)  # [b, h, q_len, k_len]
        if attn_bias is not None:
            x = x + attn_bias
        x = torch.softmax(x, dim=3)
        #
        # Attention analyse
        #        csvwriter = csv.writer(open("attention.csv","a+",newline=""))
        #
        #        temp = x.cpu().numpy()
        #        temp = temp.argmax(axis = 2)
        #
        #        csvwriter.writerows(temp.tolist())
        #        print(x.shape)

        x = self.att_dropout(x)
        x = x.matmul(v)  # [b, h, q_len, attn]

        x = x.transpose(1, 2).contiguous()  # [b, q_len, h, attn]
        x = x.view(batch_size, -1, self.num_heads * d_v)

        x = self.output_layer(x)

        assert x.size() == orig_q_size
        return x


class EncoderLayer(nn.Module):
    def __init__(self, hidden_size, ffn_size, dropout_rate, attention_dropout_rate, num_heads):
        super(EncoderLayer, self).__init__()

        self.self_attention_norm = nn.LayerNorm(hidden_size)
        self.self_attention = MultiHeadAttention(
            hidden_size, attention_dropout_rate, num_heads
        )
        self.self_attention_dropout = nn.Dropout(dropout_rate)

        self.ffn_norm = nn.LayerNorm(hidden_size)
        self.ffn = FeedForwardNetwork(hidden_size, ffn_size)
        self.ffn_dropout = nn.Dropout(dropout_rate)

    def forward(self, x, kv, attn_bias=None):
        y = self.self_attention_norm(x)
        kv = self.self_attention_norm(kv)
        y = self.self_attention(y, kv, kv, attn_bias)
        y = self.self_attention_dropout(y)
        x = x + y

        y = self.ffn_norm(x)
        y = self.ffn(y)
        y = self.ffn_dropout(y)
        x = x + y
        return x

resnet_dicts = {
    'resnet18': resnet18,
    'resnet34': resnet34,
    'resnet50': resnet50,
    'resnet101': resnet101,
    'resnet152': resnet152,
}
def call_resnet(resnet, embed_size, *args, **kwargs):
    if resnet in resnet_dicts:
        original_model = resnet_dicts[resnet](*args, **kwargs)  # 使用*args和**kwargs传递任意数量的位置参数和关键字参数
        model = resnet_feature(original_model, embed_size)
        return model
    else:
        print(f"Function {resnet} not found.")


class resnet_feature(nn.Module):
    def __init__(self, original_model, embed_size):
        super(resnet_feature, self).__init__()
        self.embed_size = embed_size
        self.features = nn.Sequential(*list(original_model.children())[:-2])
        # self.avgpool = original_model.avgpool

        # self.classifier = nn.Linear(original_model.fc.in_features, out_features)

    def forward(self, x):
        # x = self.features(self.avgpool(x))
        # x = torch.flatten(x, 1)
        # x = self.classifier(x)
        x = self.features(x)
        x = x.view(x.size(0), -1, self.embed_size)
        return x


class transform_resnet(nn.Module):
    """
    Transforms encoded with the resnet image encoded
    """
    def __init__(self, resnet_name, embed_size=128, conv_oc = 128):
        super(transform_resnet, self).__init__()

        # embed_size = 128
        # conv_oc = 128

        # Aptamer, PROTEIN Embedding
        # self.protein_embed = nn.Embedding(Protein_seq_Len, apt_embed_size, padding_idx=0)
        self.protein_embed = nn.Linear(Protein_embedding_size, embed_size)
        self.Aptamer_embed = nn.Embedding(Aptamer_seq_Len, embed_size, padding_idx=0)
        self.smiles_embed = nn.Embedding(smiles_embedding_size, embed_size, padding_idx=0)
        self.image_feature = call_resnet(resnet_name, embed_size=embed_size)

        # Global DilatedConv Module
        conv_seq = []
        ic = embed_size
        for oc in [32, 64, 64, conv_oc]:
            conv_seq.append(DilatedConvBlockA(ic, oc))
            ic = oc
        conv_seq.append(nn.AdaptiveMaxPool1d(1))
        conv_seq.append(Squeeze())
        self.conv_protein_seq = nn.Sequential(*conv_seq)

        # image
        self.conv_seq = nn.Sequential(*conv_seq)
        self.conv_Aptamer_img = nn.Sequential(*conv_seq)


        # Cross-Attention Module
        self.smi_attention_poc = EncoderLayer(128, 128, 0.1, 0.1, 2)  # 注意力机制

        self.adaptmaxpool = nn.AdaptiveMaxPool1d(1)
        self.squeeze = Squeeze()

        # Dropout
        self.cat_dropout = nn.Dropout(0.2)
        # FNN
        self.classifier = nn.Sequential(
            nn.Linear(3*conv_oc, 256),
            nn.Dropout(0.5),
            nn.PReLU(),
            nn.Linear(256, 128),
            nn.Dropout(0.5),
            nn.PReLU(),
            nn.Linear(128, 1),
        )



    def forward(self, protein_embedding, aptamer_seq, aptamer_image, smi_seq=None,):
        # D(B_s,N,L)
        protein_embed = self.protein_embed(protein_embedding)

        if aptamer_seq is not None:
            apt_embed = self.Aptamer_embed(aptamer_seq)
            apt_img_embed = self.image_feature(aptamer_image)

            seq_cross_embed = self.smi_attention_poc(apt_embed, apt_img_embed)
            apt_img_cross_embed = self.smi_attention_poc(apt_img_embed, apt_embed)

            apt_seq_cross_embed = torch.transpose(seq_cross_embed, 1, 2)
            apt_img_cross_embed = torch.transpose(apt_img_cross_embed, 1, 2)
            apt_seq_conv = self.conv_seq(apt_seq_cross_embed)
            apt_img_conv = self.conv_Aptamer_img(apt_img_cross_embed)

            protein_cross_embed = self.smi_attention_poc(protein_embed, apt_seq_conv) + self.smi_attention_poc(
                protein_embed, apt_img_conv)

            protein_embed = torch.transpose(protein_cross_embed, 1, 2)
            protein_seq_conv = self.conv_protein_seq(protein_embed)

            concat = torch.cat([protein_seq_conv, apt_seq_conv, apt_img_conv], dim=1)
            # Attention Analyse change dim from 1 to 0

            output = self.cat_dropout(concat)
            output = self.classifier(output)

            return output

        elif smi_seq is not None:
            smi_embed = self.smiles_embed(smi_seq)

            protein_cross_embed = self.smi_attention_poc(protein_embed, smi_embed)
            seq_cross_embed = self.smi_attention_poc(smi_embed, protein_embed)

            seq_cross_embed = torch.transpose(seq_cross_embed, 1, 2)
            protein_cross_embed = torch.transpose(protein_cross_embed, 1, 2)
            seq_conv = self.conv_seq(seq_cross_embed)
            protein_seq_conv = self.conv_protein_seq(protein_cross_embed)

            seq_cross_embed = self.smi_attention_poc(seq_conv.unsqueeze(dim=1), protein_seq_conv).squeeze()

            concat = torch.cat([protein_seq_conv, seq_conv, seq_cross_embed], dim=1)
            # Attention Analyse change dim from 1 to 0

            output = self.cat_dropout(concat)
            output = self.classifier(output)
            return output
        

class transform_seq(nn.Module):
    """
    Transforms encoded with the resnet image encoded
    """
    def __init__(self, embed_size=128, conv_oc = 128):
        super(transform_seq, self).__init__()

        # embed_size = 128
        # conv_oc = 128

        # Aptamer, PROTEIN Embedding
        # self.protein_embed = nn.Embedding(Protein_seq_Len, apt_embed_size, padding_idx=0)
        self.protein_embed = nn.Linear(Protein_embedding_size, embed_size)
        self.Aptamer_embed = nn.Embedding(Aptamer_seq_Len, embed_size, padding_idx=0)
        self.smiles_embed = nn.Embedding(smiles_embedding_size, embed_size, padding_idx=0)

        # Global DilatedConv Module
        conv_seq = []
        ic = embed_size
        for oc in [32, 64, 64, conv_oc]:
            conv_seq.append(DilatedConvBlockA(ic, oc))
            ic = oc
        conv_seq.append(nn.AdaptiveMaxPool1d(1))
        conv_seq.append(Squeeze())
        self.conv_protein_seq = nn.Sequential(*conv_seq)

        # image
        self.conv_seq = nn.Sequential(*conv_seq)
        self.conv_Aptamer_img = nn.Sequential(*conv_seq)

        # Cross-Attention Module
        self.smi_attention_poc = EncoderLayer(128, 128, 0.1, 0.1, 2)  # 注意力机制

        self.adaptmaxpool = nn.AdaptiveMaxPool1d(1)
        self.squeeze = Squeeze()

        # Dropout
        self.cat_dropout = nn.Dropout(0.2)
        # FNN
        self.classifier = nn.Sequential(
            nn.Linear(3*conv_oc, 256),
            nn.Dropout(0.5),
            nn.PReLU(),
            nn.Linear(256, 128),
            nn.Dropout(0.5),
            nn.PReLU(),
            nn.Linear(128, 1),
        )



    def forward(self, protein_embedding, aptamer_seq, smi_seq=None,):
        # D(B_s,N,L)
        protein_embed = self.protein_embed(protein_embedding)

        if aptamer_seq == None:
            smi_embed = self.smiles_embed(smi_seq)

            protein_cross_embed = self.smi_attention_poc(protein_embed, smi_embed)
            seq_cross_embed = self.smi_attention_poc(smi_embed, protein_embed)

            seq_cross_embed = torch.transpose(seq_cross_embed, 1, 2)
            protein_cross_embed = torch.transpose(protein_cross_embed, 1, 2)
            seq_conv = self.conv_seq(seq_cross_embed)
            protein_seq_conv = self.conv_protein_seq(protein_cross_embed)

            seq_cross_embed = self.smi_attention_poc(seq_conv.unsqueeze(dim=1), protein_seq_conv).squeeze()

            concat = torch.cat([protein_seq_conv, seq_conv, seq_cross_embed], dim=1)
            # Attention Analyse change dim from 1 to 0

            output = self.cat_dropout(concat)
            output = self.classifier(output)
            return output   

        elif smi_seq == None:
            aptamer_embed = self.Aptamer_embed(aptamer_seq)

            protein_cross_embed = self.smi_attention_poc(protein_embed, aptamer_embed)
            apt_cross_embed = self.smi_attention_poc(aptamer_embed, protein_embed)

            apt_cross_embed = torch.transpose(apt_cross_embed, 1, 2)
            protein_cross_embed = torch.transpose(protein_cross_embed, 1, 2)
            seq_conv = self.conv_seq(apt_cross_embed)
            protein_seq_conv = self.conv_protein_seq(protein_cross_embed)

            seq_cross_embed = self.smi_attention_poc(seq_conv.unsqueeze(dim=1), protein_seq_conv).squeeze()

            concat = torch.cat([protein_seq_conv, seq_conv, seq_cross_embed], dim=1)
            # Attention Analyse change dim from 1 to 0

            output = self.cat_dropout(concat)
            output = self.classifier(output)
            return output   
        


class transform_seq_linear(nn.Module):
    """
    Transforms encoded with the resnet image encoded
    """
    def __init__(self, embed_size=128, conv_oc = 128):
        super(transform_seq_linear, self).__init__()

        # embed_size = 128
        # conv_oc = 128

        # Aptamer, PROTEIN Embedding
        self.protein_embed = nn.Linear(Protein_embedding_size, embed_size)
        self.Aptamer_embed = nn.Linear(Aptamer_seq_Len, embed_size)
        self.smiles_embed = nn.Linear(Aptamer_seq_Len, embed_size)

        # self.Aptamer_embed = nn.Embedding(Aptamer_seq_Len, embed_size, padding_idx=0)
        # self.smiles_embed = nn.Embedding(smiles_embedding_size, embed_size, padding_idx=0)

        # Global DilatedConv Module
        conv_seq = []
        ic = embed_size
        for oc in [32, 64, 64, conv_oc]:
            conv_seq.append(DilatedConvBlockA(ic, oc))
            ic = oc
        conv_seq.append(nn.AdaptiveMaxPool1d(1))
        conv_seq.append(Squeeze())
        self.conv_protein_seq = nn.Sequential(*conv_seq)

        # image
        self.conv_seq = nn.Sequential(*conv_seq)
        self.conv_Aptamer_img = nn.Sequential(*conv_seq)

        # Cross-Attention Module
        self.smi_attention_poc = EncoderLayer(128, 128, 0.1, 0.1, 2)  # 注意力机制

        self.adaptmaxpool = nn.AdaptiveMaxPool1d(1)
        self.squeeze = Squeeze()

        # Dropout
        self.cat_dropout = nn.Dropout(0.2)
        # FNN
        self.classifier = nn.Sequential(
            nn.Linear(3*conv_oc, 256),
            nn.Dropout(0.5),
            nn.PReLU(),
            nn.Linear(256, 128),
            nn.Dropout(0.5),
            nn.PReLU(),
            nn.Linear(128, 1),
        )



    def forward(self, protein_embedding, aptamer_seq, smi_seq=None,):
        # D(B_s,N,L)
        protein_embed = self.protein_embed(protein_embedding)
        if aptamer_seq == None:
            smi_embed = self.smiles_embed(smi_seq)

            protein_cross_embed = self.smi_attention_poc(protein_embed, smi_embed)
            seq_cross_embed = self.smi_attention_poc(smi_embed, protein_embed)

            seq_cross_embed = torch.transpose(seq_cross_embed, 1, 2)
            protein_cross_embed = torch.transpose(protein_cross_embed, 1, 2)
            seq_conv = self.conv_seq(seq_cross_embed)
            protein_seq_conv = self.conv_protein_seq(protein_cross_embed)

            seq_cross_embed = self.smi_attention_poc(seq_conv.unsqueeze(dim=1), protein_seq_conv).squeeze()

            concat = torch.cat([protein_seq_conv, seq_conv, seq_cross_embed], dim=1)
            # Attention Analyse change dim from 1 to 0

            output = self.cat_dropout(concat)
            output = self.classifier(output)
            return output ,concat

        elif smi_seq == None:
            aptamer_embed = self.Aptamer_embed(aptamer_seq)

            protein_cross_embed = self.smi_attention_poc(protein_embed, aptamer_embed)
            apt_cross_embed = self.smi_attention_poc(aptamer_embed, protein_embed)

            apt_cross_embed = torch.transpose(apt_cross_embed, 1, 2)
            protein_cross_embed = torch.transpose(protein_cross_embed, 1, 2)
            seq_conv = self.conv_seq(apt_cross_embed)
            protein_seq_conv = self.conv_protein_seq(protein_cross_embed)

            seq_cross_embed = self.smi_attention_poc(seq_conv.unsqueeze(dim=1), protein_seq_conv).squeeze()

            concat = torch.cat([protein_seq_conv, seq_conv, seq_cross_embed], dim=1)
            # Attention Analyse change dim from 1 to 0

            output = self.cat_dropout(concat)
            output = self.classifier(output)
            return output, concat