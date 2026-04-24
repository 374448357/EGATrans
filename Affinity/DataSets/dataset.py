from pathlib import Path
import os, sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from Bio import SeqRecord,SeqIO
import math
from typing import List
# from torch_geometric.data import Dataset
from sklearn.model_selection import train_test_split
from torch.nn.utils.rnn import pad_sequence
from torchvision import transforms
from PIL import Image

from DataSets.utils import CHAR_SMI_SET, CHAR_RNA_SET, CHAR_PROTEIN_SET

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

class MyDataset(Dataset):
    def __init__(self, Affinity_path=None, protein_path=None, save_path=None):
        if save_path is None:
            df = pd.read_excel(Affinity_path)
            # print(len(df))
            df = df[df['Target chemistry'] == 'Protein']
            # print(len(df))
            # 删去没有亲和力的数据
            df = df[df['Affinity_logP'] != 0]
            # print(len(df))
            self.data = []
            self.data = pd.DataFrame(df, columns=['Affinity_logP', 'Sequence', 'TargetID', 'Apta_index'])
            for record in SeqIO.parse(protein_path, 'fasta'):
                target_id = record.name.split('|')[1]
                # print(target_id)
                self.data.loc[self.data['TargetID'] == target_id, 'Protein_seq'] = str(record.seq)

            self.data.to_excel(Affinity_path+'/../affinity_data.xlsx', index=False)
        else:
            self.data = pd.read_excel(save_path)

        self.max_seq_len = self.data['Protein_seq'].apply(len).max()
        self.max_aptamer_len = self.data['Sequence'].apply(len).max()
        self.data['len'] = len(self.data['Protein_seq'])
        # 删去一些蛋白质过大的数据
        N = 1400
        self.data = self.data[self.data['Protein_seq'].str.len() <= N]
        print(len(self.data))

    def __getitem__(self, idx):
        data_dict = {}
        Protein_seq = [CHAR_PROTEIN_SET[char] for char in self.data.iloc[idx]['Protein_seq']]
        Sequence = [CHAR_RNA_SET[char] for char in self.data.iloc[idx]['Sequence']]

        data_dict['Protein_seq'] = torch.tensor(Protein_seq, dtype=torch.int)
        data_dict['Sequence'] = torch.tensor(Sequence, dtype=torch.int)
        data_dict['Affinity_logP'] = self.data.iloc[idx]['Affinity_logP']

        return data_dict['Protein_seq'], data_dict['Sequence'], data_dict['Affinity_logP']
        # return self.data.iloc[idx]['Protein_seq'], self.data.iloc[idx]['Sequence'], self.data.iloc[idx]['Affinity_logP']
    def __len__(self):
        return len(self.data)


class MyDataset_ems(Dataset):
    def __init__(self, Affinity_path=None, protein_path=None, save_path=None, esm_embedding_file=None):
        self.esm_embedding_file = esm_embedding_file
        if save_path is None:
            df = pd.read_excel(Affinity_path)
            # print(len(df))
            df = df[df['Target chemistry'] == 'Protein']
            # print(len(df))
            # 删去没有亲和力的数据
            df = df[df['Affinity_logP'] != 0]
            # print(len(df))
            self.data = []
            self.data = pd.DataFrame(df, columns=['Affinity_logP', 'Sequence', 'TargetID', 'Apta_index'])
            for record in SeqIO.parse(protein_path, 'fasta'):
                target_id = record.name.split('|')[1]
                # print(target_id)
                self.data.loc[self.data['TargetID'] == target_id, 'Protein_seq'] = str(record.seq)

            self.data.to_excel(Affinity_path+'/../affinity_data.xlsx', index=False)
        else:
            self.data = pd.read_excel(save_path)

        self.max_seq_len = self.data['Protein_seq'].apply(len).max()
        self.max_aptamer_len = self.data['Sequence'].apply(len).max()
        self.data['len'] = len(self.data['Protein_seq'])
        # 删去一些蛋白质过大的数据
        N = 1400
        self.data = self.data[self.data['Protein_seq'].str.len() <= N]

        print(len(self.data))

    def __getitem__(self, idx):
        data_dict = {}
        Protein_seq = [CHAR_PROTEIN_SET[char] for char in self.data.iloc[idx]['Protein_seq']]
        Sequence = [CHAR_RNA_SET[char] for char in self.data.iloc[idx]['Sequence']]

        data_dict['Protein_seq'] = torch.tensor(Protein_seq, dtype=torch.int)
        data_dict['Aptamer_Sequence'] = torch.tensor(Sequence, dtype=torch.int)
        data_dict['Affinity_logP'] = self.data.iloc[idx]['Affinity_logP']
        # data_dict['Affinity_logP'] = self.data.iloc[idx]['Affinity_norm']
        protein_embedding_file = os.path.join(self.esm_embedding_file, f'{self.data.iloc[idx]["TargetID"]}.pt')
        protein_embedding = torch.load(protein_embedding_file)['representations'][33]
        data_dict['protein_embedding'] = protein_embedding

        return data_dict['protein_embedding'], data_dict['Aptamer_Sequence'], data_dict['Affinity_logP']
        # return self.data.iloc[idx]['Protein_seq'], self.data.iloc[idx]['Sequence'], self.data.iloc[idx]['Affinity_logP']

    def __len__(self):
        return len(self.data)


class MyDataset_image(Dataset):
    def __init__(self, Affinity_path=None, protein_path=None, save_path=None, esm_embedding_file=None,
                 image_file='C:\\Data\\Aptamer\\Positional_entropy',):
        self.esm_embedding_file = esm_embedding_file
        # self.transform = transform if transform else transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),]) # 将PIL图像转换为Tensor
        self.transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),]) # 将PIL图像转换为Tensor
        self.image_file = image_file
        if save_path is None:
            df = pd.read_excel(Affinity_path)
            # print(len(df))
            df = df[df['Target chemistry'] == 'Protein']
            # print(len(df))
            # 删去没有亲和力的数据
            df = df[df['Affinity_logP'] != 0]
            # print(len(df))
            self.data = []
            self.data = pd.DataFrame(df, columns=['Affinity_logP', 'Sequence', 'TargetID', 'Apta_index'])
            for record in SeqIO.parse(protein_path, 'fasta'):
                target_id = record.name.split('|')[1]
                # print(target_id)
                self.data.loc[self.data['TargetID'] == target_id, 'Protein_seq'] = str(record.seq)

            self.data.to_excel(Affinity_path+'/../affinity_data.xlsx', index=False)
        else:
            self.data = pd.read_excel(save_path)

        self.max_seq_len = self.data['Protein_seq'].apply(len).max()
        self.max_aptamer_len = self.data['Sequence'].apply(len).max()
        self.data['len'] = len(self.data['Protein_seq'])
        # 删去一些蛋白质过大的数据
        N = 1400
        self.data = self.data[self.data['Protein_seq'].str.len() <= N]

        print(len(self.data))

    def __getitem__(self, idx):
        data_dict = {}
        Protein_seq = [CHAR_PROTEIN_SET[char] for char in self.data.iloc[idx]['Protein_seq']]
        Sequence = [CHAR_RNA_SET[char] for char in self.data.iloc[idx]['Sequence']]

        data_dict['Protein_seq'] = torch.tensor(Protein_seq, dtype=torch.int)
        data_dict['Aptamer_Sequence'] = torch.tensor(Sequence, dtype=torch.int)
        data_dict['Affinity_logP'] = self.data.iloc[idx]['Affinity_logP']
        # data_dict['Affinity_logP'] = self.data.iloc[idx]['Affinity_norm']
        protein_embedding_file = os.path.join(self.esm_embedding_file, f'{self.data.iloc[idx]["TargetID"]}.pt')
        protein_embedding = torch.load(protein_embedding_file)['representations'][33]
        data_dict['protein_embedding'] = protein_embedding

        iamge_file = os.path.join(self.image_file, f'{self.data.iloc[idx]["Sequence"]}_rss_p.png')
        image = Image.open(iamge_file).convert('RGB')  # Convert image to RGB
        if self.transform:
            image = self.transform(image)
        data_dict['image'] = image

        return data_dict['protein_embedding'], data_dict['Aptamer_Sequence'], data_dict['image'],data_dict['Affinity_logP']
        # return self.data.iloc[idx]['Protein_seq'], self.data.iloc[idx]['Sequence'], self.data.iloc[idx]['Affinity_logP']

    def __len__(self):
        return len(self.data)


class MyDataset_pretrain_mutation(Dataset):
    def __init__(self, mutation_path=None, esm_embedding_file=None):
        self.esm_embedding_file = esm_embedding_file
        if mutation_path.endswith('.xlsx'):
            self.data = pd.read_excel(mutation_path)
        elif mutation_path.endswith('.csv'):
            self.data = pd.read_csv(mutation_path)
        print(len(self.data))

    def __getitem__(self, idx):
        data_dict = {}
        Protein_seq = [CHAR_PROTEIN_SET[char] for char in self.data.iloc[idx]['Protein_seq']]
        Sequence = [CHAR_RNA_SET[char] for char in self.data.iloc[idx]['inplaced_Sequence']]

        data_dict['Protein_seq'] = torch.tensor(Protein_seq, dtype=torch.int)
        data_dict['Aptamer_Sequence'] = torch.tensor(Sequence, dtype=torch.int)
        data_dict['Affinity_logP'] = np.log10(self.data.iloc[idx]['inplaced_energy'])
        # data_dict['Affinity_logP'] = self.data.iloc[idx]['inplaced_energy']
        protein_embedding_file = os.path.join(self.esm_embedding_file, f'{self.data.iloc[idx]["TargetID"]}.pt')
        protein_embedding = torch.load(protein_embedding_file)['representations'][33]
        data_dict['protein_embedding'] = protein_embedding
        
        # 加载 ipTM 值
        if 'ipTM' in self.data.columns:
            data_dict['ipTM'] = self.data.iloc[idx]['ipTM']
        else:
            data_dict['ipTM'] = 1.0

        return data_dict['protein_embedding'], data_dict['Aptamer_Sequence'], data_dict['Affinity_logP'], data_dict['ipTM']
        # return self.data.iloc[idx]['Protein_seq'], self.data.iloc[idx]['Sequence'], self.data.iloc[idx]['Affinity_logP']

    def __len__(self):
        return len(self.data)

# 连不上网
def uniport_to_sequence(uniport):
    from Bio import Entrez, UniProt, SwissProt
    handle = Entrez.efetch(db="protein", id=uniport, rettype="gb", retmode="text")
    print(handle)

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
    Protein_seq, Sequence, Affinity_logP, ipTM = zip(*batch)
    Protein_seq = pad_sequence(Protein_seq, padding_value=0, batch_first=True)
    Sequence = pad_sequence(Sequence, padding_value=0, batch_first=True)
    Affinity_logP = torch.tensor(Affinity_logP)
    ipTM = torch.tensor(ipTM)

    return Protein_seq, Sequence, Affinity_logP, ipTM

def data_collection_with_ems(batch):
    protein_embedding, Sequence, Affinity_logP = zip(*batch)
    protein_embedding = pad_sequence(protein_embedding, padding_value=0, batch_first=True)
    Sequence = pad_sequence(Sequence, padding_value=0, batch_first=True)
    Affinity_logP = torch.tensor(Affinity_logP)
    return protein_embedding, Sequence, Affinity_logP

def data_collection_image(batch):
    protein_embedding, Sequence, image, Affinity_logP = zip(*batch)
    protein_embedding = pad_sequence(protein_embedding, padding_value=0, batch_first=True)
    Sequence = pad_sequence(Sequence, padding_value=0, batch_first=True)
    image = torch.stack(image)

    Affinity_logP = torch.tensor(Affinity_logP)

    return protein_embedding, Sequence, image, Affinity_logP

def get_dataloader(datadir, test_size, batch_size, esm_embedding_file='/data2/yx/ESM_Embeddings_32/'):
    dataset = MyDataset_ems(save_path = datadir, esm_embedding_file=esm_embedding_file)
    train_data, test_data = torch.utils.data.random_split(dataset,[1-test_size, test_size])
    print('train_dataloader sample: ', len(train_data), 'test_dataloader sample: ', len(test_data))
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size, shuffle=True, collate_fn=data_collection_with_ems)
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size, collate_fn=data_collection_with_ems)
    return train_dataloader, test_dataloader

def get_dataloader_pretrained_mutation(datadir, test_size, batch_size, esm_embedding_file='/data2/yx/ESM_Embeddings_32/'):
    dataset = MyDataset_pretrain_mutation(mutation_path=datadir, esm_embedding_file=esm_embedding_file)
    train_data, test_data = torch.utils.data.random_split(dataset,[1-test_size, test_size])
    print('train_dataloader sample: ', len(train_data), 'test_dataloader sample: ', len(test_data))
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size, shuffle=True, collate_fn=data_collection_with_padding)
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size, collate_fn=data_collection_with_padding)
    return train_dataloader, test_dataloader

def get_dataloader_image(datadir, test_size, batch_size, esm_embedding_file='/data2/yx/ESM_Embeddings_32/', image_file='C:\\Data\\Aptamer\\Positional_entropy'):
    dataset = MyDataset_image(save_path=datadir, esm_embedding_file=esm_embedding_file, image_file=image_file)
    train_data, test_data = torch.utils.data.random_split(dataset,[1-test_size, test_size])
    print('train_dataloader sample: ', len(train_data), 'test_dataloader sample: ', len(test_data))
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size, shuffle=True, collate_fn=data_collection_image)
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size, collate_fn=data_collection_image)

    return train_dataloader, test_dataloader

from Bio.SeqRecord import SeqRecord
from Bio.Seq import Seq
from Bio import SeqIO


def AptaDB2fasta(in_file='./affinity_data.xlsx', out_file='./affinity_data.fasta'):
    df = pd.read_excel(in_file)

    records = []
    for (index, raw) in df.iterrows():
        record = SeqRecord(Seq(raw['Sequence']), str(raw['Apta_index']))
        record.description = ''
        records.append(record)
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    SeqIO.write(records, out_file, "fasta")



if __name__ == '__main__':
    # AptaDB2fasta()

    # dataset = MyDataset('../Aptamer_Data/interaction_affinity_logP.xlsx',
    #                     '../Aptamer_Data/unique_protein.fasta',
    #                     save_path='./affinity_data.xlsx'
    #                     )
    # train_len = int(len(dataset) * 0.9)
    # train_data, test_data = train_test_split(dataset, test_size=0.2, random_state=42)
    # train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=32, shuffle=True, collate_fn=data_collection_with_padding)
    # test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=32, shuffle=True,collate_fn=data_collection_with_padding)

    # unique_protein = get_unique_protein('../Aptamer_Data/interaction_logP.xlsx')
    # from Network.test_model import conv_model
    # model = conv_model()
    # train_dataloader, test_dataloader = get_dataloader('./affinity_data.xlsx', 0.2, 32)
    # for Protein_embedding, Aptamer_seq, Affinity_logP in train_dataloader:
    #     # print(Protein_seq, Aptamer_seq, Affinity_logP)
    #     outputs = model(Protein_embedding, Aptamer_seq)
    #
    # print(1)

    dataset = MyDataset_bindingDB(save_path='./bindingDB_affinity_data_kd.xlsx')
    pass

