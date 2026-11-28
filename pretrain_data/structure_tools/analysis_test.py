import os, sys

import pandas as pd
from Bio.PDB import PDBParser
import argparse
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
base_order = ['A', 'G', 'C', 'U']

'''
    从pdb文件读取发生突变碱基，
    从Raw_0_pred.model_idx_0.xout或者Dif_0_pred.model_idx_0.fxout读取碱基突变产生的能量改变大小
    生成原始序列、突变碱基序列的能量（预训练任务1）
    改变能量大小确定碱基是关键（预训练任务2）
'''

def process_single_struct(file_dir, original_seq, TargetID, Apta_idx):
    pdb_file = os.path.join(file_dir, 'pred.pdb')
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('complex', pdb_file)
    for model in structure:
        for chain in model:
            if chain.id == 'B':
                rna_seq = []
                rna_index = []
                for residue in chain:
                    residue_index = residue.id[1]
                    rna_seq.append(residue.resname)
                    rna_index.append(residue_index)

    energy_file = os.path.join(file_dir, f'Raw_{0}_pred.model_idx_{0}.fxout')
    with open(energy_file, 'r') as f:
        lines = f.readlines()

    start_line = 8
    data = []
    for line in lines[start_line + 1:]:
        row = line.strip().split('\t')
        data.append(row)
    df = pd.DataFrame(data, columns=lines[start_line].strip().split('\t'))
    data_ = []
    original_seq_str = str(original_seq)
    assert len(rna_index) * 8 == len(df)
    for index1, inplaced_index in enumerate(rna_index):
        for index2, base in enumerate(base_order):
            seq_inplaced = original_seq_str[:inplaced_index-1] + str(base) + original_seq_str[inplaced_index:]
            energy_inplaced = df.loc[8*index1+2*index2+1, 'total energy']

            data_.append([seq_inplaced, energy_inplaced])

    generated_data = pd.DataFrame(data_, columns=['inplaced_Sequence', 'inplaced_energy'])
    df_unique = generated_data.drop_duplicates()
    generated_data['TargetID'] = TargetID
    generated_data['Apta_index'] = Apta_idx
    return generated_data


def single_func():
    parser = argparse.ArgumentParser(description='计算序列')
    parser.add_argument("-pdbdir", '-pdb', default='D:\\FoldX\\chai1_predict\\', help="mmCIF input file", )
    args = parser.parse_args()
    print("当前工作目录:", os.getcwd())

    origin_ = pd.read_excel('../Datasets/affinity_data.xlsx')

    pdbdir = args.pdbdir
    cmds = []
    for apta_file in os.listdir(pdbdir):
        if 'Apta' not in apta_file:
            continue
        Apta_idx = apta_file
        Apta_seq = origin_.loc[origin_['Apta_index'] == Apta_idx, 'Sequence'][0]
        Protein_seq = origin_.loc[origin_['Apta_index'] == Apta_idx, 'Protein_seq'][0]
        TargetID = origin_.loc[origin_['Apta_index'] == Apta_idx, 'TargetID'][0]

        roots = os.path.join(pdbdir, apta_file)
        for root, dir, files in os.walk(roots):
            # for example in dir:
            example = '0'
            file_dir = os.path.join(root, example)
            print(file_dir)
            generated_data = process_single_struct(file_dir, Apta_seq, TargetID, Apta_idx)

        # break

            sys.exit()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='计算序列生成数据')
    parser.add_argument("-pdbdir", '-pdb', default='/public/home/yangxing/code/Aptamer_Affinity/DataSets/RNA/PRA310/PDB_new', help="mmCIF input file", )
    args = parser.parse_args()

    pdbdir = args.pdbdir
    origin_ = pd.read_excel('/public/home/yangxing/code/Aptamer_Affinity/DataSets/RNA/PRA310/splits/PRA310.csv')

    file_dirs, Apta_seqs, TargetIDs, Apta_idxs, Protein_seqs = [], [], [], [], []

    # for apta_file in os.listdir(pdbdir):
    #     # if 'Apta' not in apta_file:
    #     #     continue
    #     Apta_idx = apta_file.rsplit('_', 1)[0]
    #     Apta_seq = origin_.loc[origin_['Apta_index'] == Apta_idx, 'Sequence'].iloc[0]
    #     Protein_seq = origin_.loc[origin_['Apta_index'] == Apta_idx, 'Protein_seq'].iloc[0]
    #     TargetID = apta_file.rsplit('_', 1)[1]
    #     root = os.path.join(pdbdir, apta_file)
    #     file_dir = os.path.join(root, '0')

    #     file_dirs.append(file_dir)
    #     Apta_seqs.append(Apta_seq)
    #     Protein_seqs.append(Protein_seq)
    #     TargetIDs.append(TargetID)
    #     Apta_idxs.append(Apta_idx)

    for apta_file in os.listdir(pdbdir):
        # if 'Apta' not in apta_file:
        #     continue
        Apta_idx = apta_file.rsplit('_', 1)[0]
        Apta_seq = origin_.loc[origin_['Apta_index'] == Apta_idx, 'Sequence'].iloc[0]
        Protein_seq = origin_.loc[origin_['Apta_index'] == Apta_idx, 'Protein_seq'].iloc[0]
        TargetID = apta_file.rsplit('_', 1)[1]
        root = os.path.join(pdbdir, apta_file)
        file_dir = os.path.join(root, '0')

        file_dirs.append(file_dir)
        Apta_seqs.append(Apta_seq)
        Protein_seqs.append(Protein_seq)
        TargetIDs.append(TargetID)
        Apta_idxs.append(Apta_idx)

    num_processes = cpu_count()
    # 创建一个进程池
    # with Pool(processes=num_processes) as pool:
    #     results = pool.map(process_single_struct, zip(file_dirs, Apta_seqs, TargetIDs, Apta_idxs))
    pretrain_data = pd.DataFrame(columns=['inplaced_Sequence', 'inplaced_energy', 'TargetID', 'Apta_index'])
    p = Pool(num_processes, maxtasksperchild=1)
    map_fn = p.imap_unordered if num_processes > 1 else map
    with tqdm(total=len(file_dirs), desc='loading foldx') as pbar:
        for results in map_fn(process_single_struct, zip(file_dirs, Apta_seqs, TargetIDs, Apta_idxs)):
            pretrain_data = pd.concat([pretrain_data, results], axis=1)
            pbar.update()