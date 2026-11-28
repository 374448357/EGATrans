import random
BASES = ['A', 'U', 'C', 'G', 'T']
import RNA, math
import numpy as np

def positional_entropy(seq: str):
    fc = RNA.fold_compound(seq)
    fc.pf()
    n = len(seq)
    entropies = [0.0] * n
    bpp = fc.bpp()
    for i in range(1, n + 1):
        probs = []
        pair_sum = 0.0
        for j in range(1, n + 1):
            if i == j:
                continue
            p = bpp[i][j]
            if p > 1e-12:
                probs.append(p)
                pair_sum += p
        pu = max(0.0, 1.0 - pair_sum)
        if pu > 1e-12:
            probs.append(pu)
        entropy = -sum((p * math.log(p, 2) for p in probs if p > 0))
        entropies[i - 1] = entropy
    return entropies

def reverse_sequence(seq: str) -> str:
    """翻转序列"""
    return seq[::-1]

def append_bases(seq: str, num: int=1, base: str=None) -> str:
    """
    在序列末尾追加若干碱基
    num: 追加数量
    base: 'U' 或 'A'，如果为 None 就随机选 U/A
    """
    if base is None:
        base = random.choice(['U', 'A'])
    return seq + base * num

def selective_entropy_mutation(seq: str, threshold: float, num_mutations: int=None) -> str:
    """
    根据位置熵进行选择性突变
    seq: 原始序列
    threshold: 低于该阈值的位置不突变
    num_mutations: 可选，最大突变次数，None 表示所有高熵位置都可能突变
    """
    seq = list(seq)
    L = len(seq)
    high_entropy_positions = []
    entropy_list = positional_entropy(''.join(seq))
    for i, base in enumerate(seq):
        H = entropy_list[i]
        if H >= threshold:
            high_entropy_positions.append(i)
    if num_mutations is not None and num_mutations < len(high_entropy_positions):
        high_entropy_positions = random.sample(high_entropy_positions, num_mutations)
    for pos in high_entropy_positions:
        old_base = seq[pos]
        choices = [b for b in BASES if b != old_base]
        seq[pos] = random.choice(choices)
    return ''.join(seq)

def batch_entropy_mutation(sequences, threshold: float, num_mutations: int=None):
    """
    对序列批次进行位置熵选择性突变
    sequences: list[str]
    返回: list[str]
    """
    mutated_batch = []
    for seq in sequences:
        mutated_seq = selective_entropy_mutation(seq, threshold, num_mutations)
        mutated_batch.append(mutated_seq)
    return mutated_batch

def negative_augment(seq: str, threshold: float, num_mutations: int=None) -> str:
    """
    根据位置熵进行选择性突变
    seq: 原始序列
    threshold: 低于该阈值的位置不突变
    num_mutations: 可选，最大突变次数，None 表示所有高熵位置都可能突变
    """
    seq = list(seq)
    L = len(seq)
    high_entropy_positions = []
    entropy_list = positional_entropy(''.join(seq))
    for i, base in enumerate(seq):
        H = entropy_list[i]
        if H < threshold:
            high_entropy_positions.append(i)
    if num_mutations is not None and num_mutations < len(high_entropy_positions):
        high_entropy_positions = random.sample(high_entropy_positions, num_mutations)
    for pos in high_entropy_positions:
        old_base = seq[pos]
        choices = [b for b in BASES if b != old_base]
        seq[pos] = random.choice(choices)
    return ''.join(seq)

def selective_entropy_mutation(seq: str, threshold: float=0.5, num_mutations: int=None, mode: str='fixed', invert: bool=False) -> str:
    """
    根据位置熵进行选择性突变
    seq: 原始序列
    threshold: 阈值 (mode='fixed' 时使用数值, mode='quantile' 时作为分位数[0,1])
    num_mutations: 可选，最大突变次数，None 表示所有满足条件的位置都可能突变
    mode: 'fixed', 'quantile', 'probabilistic'
    invert: 是否反转逻辑 (True 时低熵突变概率高)
    """
    seq = list(seq)
    L = len(seq)
    entropy_list = positional_entropy(''.join(seq))
    candidate_positions = []
    if mode == 'fixed':
        for i, H in enumerate(entropy_list):
            cond = H >= threshold if not invert else H < threshold
            if cond:
                candidate_positions.append(i)
    elif mode == 'quantile':
        sorted_H = sorted(entropy_list)
        cutoff = sorted_H[int(len(sorted_H) * threshold)]
        for i, H in enumerate(entropy_list):
            cond = H >= cutoff if not invert else H < cutoff
            if cond:
                candidate_positions.append(i)
    elif mode == 'probabilistic':
        H_max = max(entropy_list) if max(entropy_list) > 0 else 1.0
        for i, H in enumerate(entropy_list):
            prob = H / H_max if not invert else 1 - H / H_max
            if random.random() < prob:
                candidate_positions.append(i)
    else:
        raise ValueError(f'Unknown mode: {mode}')
    if num_mutations is not None and num_mutations < len(candidate_positions):
        candidate_positions = random.sample(candidate_positions, num_mutations)
    for pos in candidate_positions:
        old_base = seq[pos]
        choices = [b for b in BASES if b != old_base]
        seq[pos] = random.choice(choices)
    return ''.join(seq)

class augmenter(object):

    def __init__(self, mode='reverse', append_num=3, append_base=None, entropy_threshold=0.75, num_mutations=None, entropy_mode='fixed'):
        """
        mode: 'reverse', 'append', 'entropy_mutation'
        append_num: 追加碱基数量，仅在 mode='append' 时有效
        append_base: 追加碱基类型 'U' 或 'A'，None 表示随机选 U/A，仅在 mode='append' 时有效
        entropy_threshold: 熵阈值，仅在 mode='entropy_mutation' 时有效
        num_mutations: 最大突变次数，仅在 mode='entropy_mutation' 时有效
        """
        self.mode = mode
        self.append_num = append_num
        self.append_base = append_base
        self.entropy_threshold = entropy_threshold
        self.num_mutations = num_mutations
        self.entropy_mode = entropy_mode

    def __call__(self, seqs):
        if isinstance(seqs, (list, tuple)):
            return [self._augment_one(seq) for seq in seqs]
        elif isinstance(seqs, str):
            return self._augment_one(seqs)
        else:
            raise TypeError('Input must be a string or a list/tuple of strings')

    def _augment_one(self, seq):
        if self.mode == 'weak':
            chosen_mode = random.choice(['reverse', 'append'])
        else:
            chosen_mode = self.mode
        if chosen_mode == 'reverse':
            return reverse_sequence(seq)
        elif chosen_mode == 'append':
            return append_bases(seq, self.append_num, self.append_base)
        elif chosen_mode == 'entropy_mutation':
            return selective_entropy_mutation(seq, threshold=self.entropy_threshold, num_mutations=self.num_mutations, mode=self.entropy_mode, invert=False)
        elif chosen_mode == 'negative':
            return selective_entropy_mutation(seq, threshold=self.entropy_threshold, num_mutations=self.num_mutations, mode=self.entropy_mode, invert=True)
        else:
            raise ValueError(f'Unknown augmentation mode: {chosen_mode}')

class augmenters(augmenter):

    def __init__(self, mode=None, append_num=3, append_base=None, entropy_threshold=0.75, num_mutations=None, entropy_mode='fixed'):
        super().__init__(mode, append_num, append_base, entropy_threshold, num_mutations, entropy_mode)

    def weak_augment(self, seqs):
        self.mode = 'weak'
        return self(seqs)

    def strong_augment(self, seqs):
        self.mode = 'entropy_mutation'
        return self(seqs)

    def negative_augment(self, seqs):
        self.mode = 'negative'
        return self(seqs)
