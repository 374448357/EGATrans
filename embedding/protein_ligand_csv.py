import os,sys
from argparse import FileType, ArgumentParser
import pandas as pd
from tqdm import tqdm

parser = ArgumentParser()
parser.add_argument('--out_file', type=str, default="../data/protein_processed_ligand_csv.csv")
parser.add_argument('--protein_path', type=str, default="E:/Data/PDBbind/PDBBind_processed", help='Path to a single PDB file. If this is not None then it will be used instead of the --protein_ligand_csv')
args = parser.parse_args()

out_file = args.out_file
protein_path = args.protein_path
names = os.listdir(protein_path)

# assert len(names) == 19443

df = pd.DataFrame(columns=['complex_name','protein_path','ligand_description','protein_sequence'])

protein_paths = [os.path.join(protein_path, name, name+'_protein_processed.pdb') for name in names]
ligand_descriptions = [os.path.join(protein_path, name, name+'_ligand.mol2') for name in names]

df['complex_name'] = names
df['protein_path'] = protein_paths
df['ligand_description'] = ligand_descriptions

# assert len(sum(df['complex_name'] == df['protein_path'][:4])) == 19443
# assert len(sum(df['complex_name'] == df['ligand_description'][:4])) == 19443

df.to_csv(out_file, index=False,)