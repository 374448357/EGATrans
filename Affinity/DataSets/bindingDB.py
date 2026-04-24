from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from Bio import SeqRecord,SeqIO
import os, sys
from sklearn.model_selection import train_test_split
from DataSets.dataset import CHAR_SMI_SET, data_collection_with_ems

def unique_protein(filename='E:\\Data\\BindingDB\\BindingDB_All.tsv', key_='UniProt (SwissProt) Primary ID of Target Chain'):
    if filename.endswith('.tsv'):
        datasets = pd.read_csv(
            filename,
            sep='\t',
            on_bad_lines='skip',
        )
    elif filename.endswith('.xlsx'):
        datasets = pd.read_excel(
            filename,
            on_bad_lines='skip',
        )
    elif filename.endswith('.csv'):
        datasets = pd.read_csv(
            filename,
            sep=',',
            on_bad_lines='skip',
        )
    # print(datasets.shape)
    # datasets_subset = datasets.loc[:3000]
    # datasets_subset.to_csv('E:\\Data\\BindingDB\\BindingDB_subset.tsv', sep='\t', index=False)
    unique_target_uniportid = []
    group_ = datasets.groupby(key_)
    for name, group_indices in group_.groups.items():
        unique_target_uniportid.append([name, len(group_indices)])

    # unique_target_uniportid = set(unique_target_uniportid)
    df = pd.DataFrame(unique_target_uniportid, columns=['protein', 'same_number'])

    df.to_excel('unique_protein.xlsx', index=False)

def get_same_proteins_pair(filename: str, key_='UniProt (SwissProt) Primary ID of Target Chain') -> pd.DataFrame:
    datasets = pd.read_csv(
        filename,
        sep='\t',
        on_bad_lines='skip',
    )

    protein_ligand_pair = pd.DataFrame(columns=datasets.columns)
    unique_protein = pd.read_excel('./Aptamer_unique_protein.xlsx')
    unique_target_uniportid = unique_protein['protein'].unique()
    group_ = datasets.groupby(key_)


    for name, group_indices in group_.groups.items():
        if name in unique_target_uniportid:
            protein_ligand_pair = pd.concat([protein_ligand_pair, datasets.iloc[group_indices]], ignore_index=True)

    protein_ligand_pair.to_excel('./BindingDB_subset.xlsx', index=False)

class MyDataset_bindingDB(Dataset):
    def __init__(self, Affinity_path=None, save_path=None, esm_embedding_file=None):
        self.esm_embedding_file = esm_embedding_file
        if save_path is None:
            df = pd.read_excel(Affinity_path)
            # print(len(df))
            self.data = pd.DataFrame(df, columns=['Ligand SMILES', 'UniProt (SwissProt) Primary ID of Target Chain', 'Ki (nM)', 'Kd (nM)'])

            ki_index = self.data.loc[~self.data['Ki (nM)'].isna()].index.tolist()
            kd_index = self.data.loc[~self.data['Kd (nM)'].isna()].index.tolist()
            index_ = list(set(ki_index + kd_index))
            # kd_index = self.data.loc[~self.data['Kd (nM)'].isna()].index.tolist()
            # index_ = list(set(kd_index))

            self.data = self.data.iloc[index_]
            '''没有logP'''
            # self.data['logP'] = -np.log10(self.data['Kd (nM)']/1e9)

            self.data.to_excel(Affinity_path+'/../bindingDB_affinity_data.xlsx', index=False)
        else:
            self.data = pd.read_excel(save_path)
        self.data.fillna(0, inplace=True)

        print(len(self.data))

    def __getitem__(self, idx):
        data_dict = {}
        Sequence = [CHAR_SMI_SET[char] for char in self.data.iloc[idx]['Ligand SMILES']]
        data_dict['Sequence'] = torch.tensor(Sequence, dtype=torch.int)
        data_dict['Affinity_logP'] = self.data.iloc[idx]['logP']

        # data_dict['Affinity_logP'] = self.data.iloc[idx]['Affinity_norm']
        protein_embedding_file = os.path.join(self.esm_embedding_file, f'{self.data.iloc[idx]["UniProt (SwissProt) Primary ID of Target Chain"]}.pt')
        protein_embedding = torch.load(protein_embedding_file)['representations'][33]
        data_dict['protein_embedding'] = protein_embedding

        return data_dict['protein_embedding'], data_dict['Sequence'], data_dict['Affinity_logP']
        # return self.data.iloc[idx]['Protein_seq'], self.data.iloc[idx]['Sequence'], self.data.iloc[idx]['Affinity_logP']

    def __len__(self):
        return len(self.data)

def get_bindingDB_dataloader(datadir, test_size=0.2, batch_size=512):
    dataset = MyDataset_bindingDB(save_path = datadir, esm_embedding_file='C:\\Data\\ESM_Embeddings_32\\')
    train_data, test_data = train_test_split(dataset, test_size=test_size, random_state=42)
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size, shuffle=True, collate_fn=data_collection_with_ems)
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size, collate_fn=data_collection_with_ems)

    return train_dataloader, test_dataloader


if __name__ == '__main__':
    # unique_protein()
    #
    # Aptamer_unique = pd.read_excel('..\\DataSets\\Aptamer_unique_protein.xlsx')
    # bindingDB_unique = pd.read_excel('..\\DataSets\\bindingDB_unique_protein.xlsx')
    #
    # for index, i in Aptamer_unique.iterrows():
    #     if (bindingDB_unique['protein'] == i['protein']).sum() == 1:
    #         Aptamer_unique.loc[index, 'same'] = 1
    #         Aptamer_unique.loc[index, 'bindingDB_number'] = (
    #             bindingDB_unique[bindingDB_unique['protein'] == i['protein']]['number'].values)
    #     else:
    #         Aptamer_unique.loc[index, 'same'] = 0
    #         Aptamer_unique.loc[index, 'bindingDB_number'] = 0
    # Aptamer_unique.to_excel('test.xlsx', index=False)


    # get_same_proteins_pair(filename='D:\\Data\\BindingDB\\BindingDB_All.tsv')
    train_dataloader, test_dataloader = get_bindingDB_dataloader('bindingDB_affinity_data_kd.xlsx')
    for batch in train_dataloader:
        print(batch)
        sys.exit()
    pass