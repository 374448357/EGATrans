from pathlib import Path
import os, sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from Bio import SeqRecord,SeqIO
import math
from typing import List
# from torch_geometric.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
from torch.nn.utils.rnn import pad_sequence
from torchvision import transforms
from PIL import Image

CHAR_SMI_SET = {"(": 1, ".": 2, "0": 3, "2": 4, "4": 5, "6": 6, "8": 7, "@": 8,
                "B": 9, "D": 10, "F": 11, "H": 12, "L": 13, "N": 14, "P": 15, "R": 16,
                "T": 17, "V": 18, "Z": 19, "\\": 20, "b": 21, "d": 22, "f": 23, "h": 24,
                "l": 25, "n": 26, "r": 27, "t": 28, "#": 29, "%": 30, ")": 31, "+": 32,
                "-": 33, "/": 34, "1": 35, "3": 36, "5": 37, "7": 38, "9": 39, "=": 40,
                "A": 41, "C": 42, "E": 43, "G": 44, "I": 45, "K": 46, "M": 47, "O": 48,
                "S": 49, "U": 50, "W": 51, "Y": 52, "[": 53, "]": 54, "a": 55, "c": 56,
                "e": 57, "g": 58, "i": 59, "m": 60, "o": 61, "s": 62, "u": 63, "y": 64}

CHAR_RNA_SET = {'A': 1, 'T': 2, 'C':3, 'G':4, 'U':5, 
                'a': 1, 't': 2, 'c':3, 'g':4, 'u':5,
                'N':0, '_':0, '-':0, 'B':0}

CHAR_PROTEIN_SET = {}
for index in range(26):
    CHAR_PROTEIN_SET[chr(index + 65)] = index + 1
    CHAR_PROTEIN_SET[chr(index + 97)] = index + 1
CHAR_SMI_SET_LEN = len(set(CHAR_SMI_SET.values()))
CHAR_RNA_SET_LEN = len(set(CHAR_RNA_SET.values()))
CHAR_PROTEIN_SET_LEN = len(set(CHAR_PROTEIN_SET.values()))



def label_smiles(line, max_smi_len):
    X = np.zeros(max_smi_len, dtype=np.int)
    for i, ch in enumerate(line[:max_smi_len]):
        X[i] = CHAR_SMI_SET[ch] - 1

    return X

def rotation(x,y,r):
    if r == 0:
        return (x,y)
    else:
        tempx = x * math.cos(r) + y * math.sin(r)
        tempy = y * math.cos(r) - x * math.sin(r)
        return (tempx,tempy)

def td_rotation(x,y,z,x_t,y_t,z_t,r1,r2,r3):
    x -= x_t
    y -= y_t
    z -= z_t
    x,y = rotation(x,y,r1)
    y,z = rotation(y,z,r2)
    x,z = rotation(x,z,r3)
    x += x_t
    y += y_t
    z += z_t
    return (x,y,z)

class Dataset_ems(Dataset):
    def __init__(self, data=None, esm_embedding_file=None):
        self.esm_embedding_file = esm_embedding_file
        self.data = data
        self.max_seq_len = self.data['Protein sequence'].apply(len).max()
        # print('max_seq_len:', self.max_seq_len)
        self.max_aptamer_len = self.data['DNA/RNA sequence'].apply(len).max()
        self.data['len'] = len(self.data['Protein sequence'])
        # 删去一些蛋白质过大的数据
        # N = 1400
        # self.data = self.data[self.data['Protein sequence'].str.len() <= N]

        print('total data sample :',len(self.data))

    def __getitem__(self, idx):
        data_dict = {}
        Protein_seq = [CHAR_PROTEIN_SET[char] for char in self.data.iloc[idx]['Protein sequence']]
        Sequence = [CHAR_RNA_SET[char] for char in self.data.iloc[idx]['DNA/RNA sequence']]

        data_dict['Protein_seq'] = F.one_hot(torch.tensor(Protein_seq, dtype=torch.long), num_classes=CHAR_PROTEIN_SET_LEN).float()
        data_dict['Aptamer_Sequence'] = F.one_hot(torch.tensor(Sequence, dtype=torch.long), num_classes=CHAR_RNA_SET_LEN).float() 
        data_dict['label'] = self.data.iloc[idx]['label']
        # data_dict['Affinity_logP'] = self.data.iloc[idx]['Affinity_norm']
        protein_embedding_file = os.path.join(self.esm_embedding_file, f'{self.data.iloc[idx]["Target_ID"]}.pt')
        protein_embedding = torch.load(protein_embedding_file, weights_only=True)['representations'][36]
        data_dict['protein_embedding'] = protein_embedding

        return data_dict['protein_embedding'], data_dict['Aptamer_Sequence'], data_dict['label']
        # return self.data.iloc[idx]['Protein_seq'], self.data.iloc[idx]['Sequence'], self.data.iloc[idx]['Affinity_logP']

    def __len__(self):
        return len(self.data)

class Dataset_seq(Dataset):
    def __init__(self, data=None, esm_embedding_file=None):
        self.esm_embedding_file = esm_embedding_file
        self.data = data
        self.max_seq_len = self.data['Protein sequence'].apply(len).max()
        # print('max_seq_len:', self.max_seq_len)
        self.max_aptamer_len = self.data['DNA/RNA sequence'].apply(len).max()
        self.data['len'] = len(self.data['Protein sequence'])
        # 删去一些蛋白质过大的数据
        # N = 1400
        # self.data = self.data[self.data['Protein sequence'].str.len() <= N]
        count_label(self.data)
        print('total data sample :',len(self.data))

    def __getitem__(self, idx):
        data_dict = {}
        Protein_seq = [CHAR_PROTEIN_SET[char] for char in self.data.iloc[idx]['Protein sequence']]
        # Sequence = [CHAR_RNA_SET[char] for char in self.data.iloc[idx]['DNA/RNA sequence']]
        Sequence = self.data.iloc[idx]['DNA/RNA sequence']
        data_dict['Protein_seq'] = torch.tensor(Protein_seq, dtype=torch.long)
        data_dict['Aptamer_Sequence'] =  Sequence # torch.tensor(Sequence, dtype=torch.long)
        data_dict['label'] = self.data.iloc[idx]['label']
        # data_dict['Affinity_logP'] = self.data.iloc[idx]['Affinity_norm']
        protein_embedding_file = os.path.join(self.esm_embedding_file, f'{self.data.iloc[idx]["Target_ID"]}.pt')
        protein_embedding = torch.load(protein_embedding_file, weights_only=True)['representations'][36]
        data_dict['protein_embedding'] = protein_embedding

        return data_dict['protein_embedding'], data_dict['Aptamer_Sequence'], data_dict['Protein_seq'], data_dict['label']
        # return self.data.iloc[idx]['Protein_seq'], self.data.iloc[idx]['Sequence'], self.data.iloc[idx]['Affinity_logP']

    def __len__(self):
        return len(self.data)

def seq_to_onehot(sequences):
    tensors = [
        torch.tensor([CHAR_RNA_SET.get(ch, CHAR_RNA_SET["N"]) for ch in seq], dtype=torch.long)
        for seq in sequences
    ]
    padded = pad_sequence(tensors, batch_first=True, padding_value=CHAR_RNA_SET["N"])
    # padded已经是张量，直接转换dtype并应用one_hot，无需再次使用torch.tensor()
    sequence_onehot = F.one_hot(padded.to(torch.long), num_classes=CHAR_RNA_SET_LEN).float() 
    return sequence_onehot

# 连不上网
def uniport_to_sequence(uniport):
    from Bio import Entrez, UniProt, SwissProt
    handle = Entrez.efetch(db="protein", id=uniport, rettype="gb", retmode="text")
    print(handle)

# 统计标签的数量
def count_label(data):
    print('class label:', data['Class label'].unique(), 'total data', len(data))

    count_0 = (data['label'] == 0).sum()
    count_1 = (data['label'] == 1).sum()
    print(f'label 0: {count_0}, label 1: {count_1}')
    
def resample_data(df):
    df_majority = df[df.label == 0]
    df_minority = df[df.label == 1]

    df_minority_upsampled = resample(df_minority, 
                                    replace=True,      # 允许重复
                                    n_samples=len(df_majority), 
                                    random_state=42)

    df_balanced = pd.concat([df_majority, df_minority_upsampled])
    return df_balanced


# 统计所有的unique protein
# 在uniport下载对应fasta文件
def get_unique_protein(data_path='../Aptamer_Data/interaction_logP.xlsx'):
    df = pd.read_excel(data_path)
    # print(len(df))
    df = df[df['Target chemistry'] == 'Protein']
    # print(len(df))
    # 删去没有亲和力的数据
    df = df[df['Affinity_logP'] != 0]
    # print(len(df))
    unique_protein = set(df['TargetID'])
    unique_protein = pd.DataFrame(unique_protein, columns=['protein'])
    for index, raw in unique_protein.iterrows():
        unique_protein.loc[index,'number'] = (df['TargetID'] == raw['protein']).sum()

    unique_protein.to_excel('Aptamer_unique_protein.xlsx', index=False)
    return unique_protein


def data_collection_with_padding(batch):
    Protein_seq, Sequence, Affinity_logP = zip(*batch)
    Protein_seq = pad_sequence(Protein_seq, padding_value=0, batch_first=True)
    Sequence = pad_sequence(Sequence, padding_value=0, batch_first=True)
    Affinity_logP = torch.tensor(Affinity_logP)

    return Protein_seq, Sequence, Affinity_logP

def data_collection_with_ems(batch):
    protein_embedding, Sequence, Affinity_logP = zip(*batch)
    protein_embedding = pad_sequence(protein_embedding, padding_value=0, batch_first=True)
    Sequence = pad_sequence(Sequence, padding_value=0, batch_first=True)
    Affinity_logP = torch.tensor(Affinity_logP)
    return protein_embedding, Sequence, Affinity_logP

def data_collection_with_seq(batch):
    protein_embedding, aptamer_seq, Protein_seq, Affinity_logP = zip(*batch)
    # print(aptamer_seq)
    protein_embedding = pad_sequence(protein_embedding, padding_value=0, batch_first=True)
    aptamer_seq = aptamer_seq # pad_sequence(aptamer_seq, padding_value=0, batch_first=True)
    Protein_seq = pad_sequence(Protein_seq, padding_value=0, batch_first=True)
    Affinity_logP = torch.tensor(Affinity_logP)
    return protein_embedding, aptamer_seq, Protein_seq, Affinity_logP


def get_dataloader(datadir, test_size, batch_size, esm_embedding_file='/public/home/yangxing/code/NAMatch/data/protein_embedding'):
    dataset = Dataset_ems(save_path = datadir, esm_embedding_file=esm_embedding_file)
    train_data, test_data = torch.utils.data.random_split(dataset,[1-test_size, test_size])
    print('train_dataloader sample: ', len(train_data), 'test_dataloader sample: ', len(test_data))
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size, shuffle=True, collate_fn=data_collection_with_ems)
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size, collate_fn=data_collection_with_ems)
    return train_dataloader, test_dataloader

                           

def get_dataloader_ems(datadir, batch_size=32, esm_embedding_file='/public/home/yangxing/code/NAMatch/data/protein_embedding', balance=True, resample_flag=False):
    data = pd.read_excel(datadir)
    data['label'] = data['Class label'].map({"negative": 0, "positive": 1})
    # data['split'] = data.iloc['Dataset'].map({"test dataset": 0, "training dataset": 1}) # test dataset training dataset
    train_df = data[data["Dataset"] == "training dataset"]
    test_df  = data[data["Dataset"] == "test dataset"]
    sampler = None
    shuffle = True

    # 重采样正样本
    if resample_flag:
        train_df = resample_data(train_df)
    # count_label(train_df)
    # 样本加权
    if balance:
        num_pos = sum(train_df['label']==1)
        num_neg = sum(train_df['label']==0)
        weight_pos = num_neg / num_pos
        weight_neg = 1.0                
        sample_weights = [weight_pos if l==1 else weight_neg for l in train_df['label']]
        sampler = WeightedRandomSampler(weights=sample_weights,
                                        num_samples=len(sample_weights),
                                        replacement=True)
        shuffle = False
    train_data = Dataset_ems(data = train_df, esm_embedding_file=esm_embedding_file)
    test_data = Dataset_ems(data = test_df, esm_embedding_file=esm_embedding_file)
    print('shuffle', shuffle)
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size, collate_fn=data_collection_with_ems, sampler=sampler, shuffle=shuffle)
    # train_dataloader = torch.utils.data.DataLoader(train_data, batch_size, collate_fn=data_collection_with_ems, shuffle=shuffle)
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size, collate_fn=data_collection_with_ems)
    return train_dataloader, test_dataloader



def get_dataloader_seq(datadir, batch_size=32, esm_embedding_file='/public/home/yangxing/code/NAMatch/data/protein_embedding', balance=True, resample_flag=False):
    data = pd.read_excel(datadir)
    data['label'] = data['Class label'].map({"negative": 0, "positive": 1})
    # data['split'] = data.iloc['Dataset'].map({"test dataset": 0, "training dataset": 1}) # test dataset training dataset
    train_df = data[data["Dataset"] == "training dataset"]
    test_df  = data[data["Dataset"] == "test dataset"]
    sampler = None
    shuffle = True

    # 重采样正样本
    if resample_flag:
        train_df = resample_data(train_df)
    # count_label(train_df)
    # 样本加权
    if balance:
        num_pos = sum(train_df['label']==1)
        num_neg = sum(train_df['label']==0)
        weight_pos = num_neg / num_pos
        weight_neg = 1.0                
        sample_weights = [weight_pos if l==1 else weight_neg for l in train_df['label']]
        sampler = WeightedRandomSampler(weights=sample_weights,
                                        num_samples=len(sample_weights),
                                        replacement=True)
        shuffle = False
    train_data = Dataset_seq(data = train_df, esm_embedding_file=esm_embedding_file)
    test_data = Dataset_seq(data = test_df, esm_embedding_file=esm_embedding_file)
    print('shuffle', shuffle)
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size, collate_fn=data_collection_with_seq, sampler=sampler, shuffle=shuffle, pin_memory=False, prefetch_factor=1, num_workers=1)
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size, collate_fn=data_collection_with_seq, pin_memory=False, prefetch_factor=1, num_workers=1)
    return train_dataloader, test_dataloader


class Dataset_ood(Dataset):
    """
    用于OOD（Out-of-Distribution）评估的数据集类，支持按照蛋白质进行分割
    """
    def __init__(self, data=None, esm_embedding_file=None):
        self.esm_embedding_file = esm_embedding_file
        self.data = data
        # 获取最大序列长度
        self.max_seq_len = self.data['Protein sequence'].apply(len).max()
        self.max_aptamer_len = self.data['DNA/RNA sequence'].apply(len).max()
        self.data['len'] = len(self.data['Protein sequence'])
        
        # 存储蛋白质ID信息
        if 'Target_ID' in self.data.columns:
            self.protein_ids = self.data['Target_ID'].unique()
        else:
            self.protein_ids = None
        
        print(f'total data sample: {len(self.data)}')
        if self.protein_ids is not None:
            print(f'total unique proteins: {len(self.protein_ids)}')

    def __getitem__(self, idx):
        data_dict = {}
        # 获取蛋白质序列和适配体序列
        Protein_seq = [CHAR_PROTEIN_SET[char] for char in self.data.iloc[idx]['Protein sequence']]
        Sequence = self.data.iloc[idx]['DNA/RNA sequence']
        
        # 存储数据到字典
        data_dict['Protein_seq'] = torch.tensor(Protein_seq, dtype=torch.long)
        data_dict['Aptamer_Sequence'] = Sequence
        data_dict['label'] = self.data.iloc[idx]['label']
        
        # 加载蛋白质嵌入
        if 'Target_ID' in self.data.columns:
            protein_embedding_file = os.path.join(self.esm_embedding_file, f'{self.data.iloc[idx]["Target_ID"]}.pt')
            protein_embedding = torch.load(protein_embedding_file, weights_only=True)['representations'][36]
            data_dict['protein_embedding'] = protein_embedding
        
        return data_dict['protein_embedding'], data_dict['Aptamer_Sequence'], data_dict['Protein_seq'], data_dict['label']

    def __len__(self):
        return len(self.data)


def get_dataloader_ood(datadir, batch_size=32, esm_embedding_file='/public/home/yangxing/code/NAMatch/data/protein_embedding', 
                      ood_ratio=0.2, balance=True, resample_flag=False, random_state=42):
    """
    获取按照蛋白质分割的OOD数据加载器
    
    参数:
    datadir: 数据文件路径
    batch_size: 批次大小
    esm_embedding_file: 蛋白质嵌入文件目录
    ood_ratio: 用于OOD测试集的蛋白质比例
    balance: 是否进行样本加权平衡
    resample_flag: 是否重采样正样本
    random_state: 随机种子，用于可重复的分割
    
    返回:
    train_dataloader: 训练数据加载器
    ood_dataloader: OOD测试数据加载器
    """
    # 加载数据
    data = pd.read_excel(datadir)
    data['label'] = data['Class label'].map({"negative": 0, "positive": 1})
    
    # 检查是否有Target_ID列
    if 'Target_ID' not in data.columns:
        raise ValueError("数据文件中缺少'Target_ID'列，无法按照蛋白质进行OOD分割")
    
    # 获取所有唯一的蛋白质ID
    unique_proteins = data['Target_ID'].unique()
    print(f'总共有 {len(unique_proteins)} 个唯一的蛋白质')
    
    # 随机选择一定比例的蛋白质作为OOD测试集
    np.random.seed(random_state)
    ood_protein_count = int(len(unique_proteins) * ood_ratio)
    ood_proteins = np.random.choice(unique_proteins, size=ood_protein_count, replace=False)
    
    # 分割数据
    ood_df = data[data['Target_ID'].isin(ood_proteins)]
    train_df = data[~data['Target_ID'].isin(ood_proteins)]
    
    print(f'OOD数据集: {len(ood_df)} 个样本，来自 {len(ood_proteins)} 个蛋白质')
    print(f'训练数据集: {len(train_df)} 个样本，来自 {len(unique_proteins) - len(ood_proteins)} 个蛋白质')
    
    # 统计标签分布
    print('OOD数据集标签分布:')
    count_0_ood = (ood_df['label'] == 0).sum()
    count_1_ood = (ood_df['label'] == 1).sum()
    print(f'  label 0: {count_0_ood}, label 1: {count_1_ood}')
    
    print('训练数据集标签分布:')
    count_0_train = (train_df['label'] == 0).sum()
    count_1_train = (train_df['label'] == 1).sum()
    print(f'  label 0: {count_0_train}, label 1: {count_1_train}')
    
    # 重采样正样本
    if resample_flag:
        train_df = resample_data(train_df)
        print(f'重采样后的训练数据集大小: {len(train_df)}')
    
    # 样本加权
    sampler = None
    shuffle = True
    if balance:
        num_pos = sum(train_df['label']==1)
        num_neg = sum(train_df['label']==0)
        weight_pos = num_neg / num_pos
        weight_neg = 1.0                
        sample_weights = [weight_pos if l==1 else weight_neg for l in train_df['label']]
        sampler = WeightedRandomSampler(weights=sample_weights,
                                        num_samples=len(sample_weights),
                                        replacement=True)
        shuffle = False
    
    # 创建数据集实例
    train_data = Dataset_ood(data=train_df, esm_embedding_file=esm_embedding_file)
    ood_data = Dataset_ood(data=ood_df, esm_embedding_file=esm_embedding_file)
    
    # 创建数据加载器
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size, 
                                                 collate_fn=data_collection_with_seq, 
                                                 sampler=sampler, 
                                                 shuffle=shuffle, 
                                                 pin_memory=True, 
                                                 prefetch_factor=1, 
                                                 num_workers=1)
    
    ood_dataloader = torch.utils.data.DataLoader(ood_data, batch_size, 
                                               collate_fn=data_collection_with_seq, 
                                               shuffle=False, 
                                               pin_memory=True, 
                                               prefetch_factor=1, 
                                               num_workers=1)
    
    return train_dataloader, ood_dataloader




if __name__ == '__main__':

    train_dataloader, test_dataloader = get_dataloader_seq('/public/home/yangxing/code/NAMatch/data/aptamerbase.xlsx', balance=False, resample_flag=False, batch_size=256)

    rain_dataloader, test_dataloader = get_dataloader_ood('/public/home/yangxing/code/NAMatch/data/aptamerbase.xlsx', balance=False, resample_flag=False, batch_size=256,ood_ratio=0.2)

    for data in train_dataloader:
        print(data[1])
        print(data[2].shape)
        encode = seq_to_onehot(data[1])
        print(encode.shape)
    sys.exit()
    pass

