import os, sys
import pandas as pd
import numpy as np

def Affinity_trans(Affinity):
    Affinity_trans_data = -np.log(Affinity)
    return Affinity_trans_data

def convert_to_logP(value):
    value = str(value)
    if 'mM' in value:
        num = float(value.split()[-2]) / 1e3
    elif 'uM' in value:
        num = float(value.split()[-2]) / 1e6
    elif 'nM' in value:
        num = float(value.split()[-2]) / 1e9
    elif 'pM' in value:
        num = float(value.split()[-2]) / 1e12
    elif 'fM' in value:
        num = float(value.split()[-2]) / 1e15
    else:
        num = np.nan
    logP = -np.log10(num) if num is not np.nan else 0
    return logP


def AptaDB_process(filename):
    AptaDB_data = pd.read_excel(filename)
    for index, row in AptaDB_data.iterrows():
        AptaDB_data.loc[index, 'Affinity_logP'] = convert_to_logP(row['Affinity'])
    AptaDB_data.to_excel(filename.replace('.', '_logP.'), index=False)
    return AptaDB_data

if __name__ == '__main__':
    AptaDB_data = AptaDB_process('interaction_affinity.xlsx')
    print('testing')

