
import os
import sys
from argparse import ArgumentParser

import torch
from tqdm import tqdm


parser = ArgumentParser()
parser.add_argument('--esm_embeddings_path', type=str, default='/public/home/yangxing/embedding/screen', help='')
parser.add_argument('--output_path', type=str, default='E:/Data/PDBbind/esm2_3billion_embeddings.pt', help='')
args = parser.parse_args()

dict = {}
for filename in tqdm(os.listdir(args.esm_embeddings_path)):
    data = torch.load(os.path.join(args.esm_embeddings_path,filename))['representations'][33]
    print(filename.split('_')[0]+filename.rsplit('_',1)[0][0])
    sys.exit()
    dict[filename.split('_')[0]+filename.rsplit('_',1)[0][0]] = data

torch.save(dict,args.output_path)