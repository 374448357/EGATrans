import os
import sys
from argparse import FileType, ArgumentParser

import numpy as np
import pandas as pd
from tqdm import tqdm
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord
from Bio.Seq import Seq

parser = ArgumentParser()
parser.add_argument('--out_file', type=str, default="../DataSets/prepared_for_esm_processed.fasta")
parser.add_argument('--unique_protein_file', type=str, default='../DataSets/Aptamer_unique_protein.xlsx')
parser.add_argument('--Seq_protein_file', type=str, default='../DataSets/affinity_data.xlsx', )
args = parser.parse_args()

seq_df = pd.read_excel(args.Seq_protein_file)
protein_df = pd.read_excel(args.unique_protein_file)

for index, item in protein_df.iterrows():
    protein_df.loc[index, 'Protein_seq'] = seq_df[seq_df['TargetID'] == item['protein']].iloc[0]['Protein_seq']

records = []
for index, item in protein_df.iterrows():
    record = SeqRecord(Seq(item['Protein_seq']), id=item['protein'])
    record.description = item['protein']
    records.append(record)
os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
SeqIO.write(records, args.out_file, "fasta")