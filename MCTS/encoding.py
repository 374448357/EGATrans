"""Historical six-channel encoding and zero-category padding, unchanged."""
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
CHAR_RNA_SET = {'A':1, 'T':2, 'C':3, 'G':4, 'U':5,
                'a':1, 't':2, 'c':3, 'g':4, 'u':5, 'N':0, '_':0, '-':0, 'B':0}
CHAR_RNA_SET_LEN = len(set(CHAR_RNA_SET.values()))

def seq_to_onehot(sequences):
    tensors = [
        torch.tensor([CHAR_RNA_SET.get(ch, CHAR_RNA_SET["N"]) for ch in seq], dtype=torch.long)
        for seq in sequences
    ]
    padded = pad_sequence(tensors, batch_first=True, padding_value=CHAR_RNA_SET["N"])
    # padded已经是张量，直接转换dtype并应用one_hot，无需再次使用torch.tensor()
    sequence_onehot = F.one_hot(padded.to(torch.long), num_classes=CHAR_RNA_SET_LEN).float() 
    return sequence_onehot
