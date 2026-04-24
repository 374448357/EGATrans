import random
# from positional_entropy import positional_entropy

# 定义可用字符集（RNA/DNA）
BASES = ["A", "U", "C", "G", "T"]

import RNA, math
import numpy as np

def positional_entropy(seq: str):
    fc = RNA.fold_compound(seq)
    fc.pf()  # compute partition function

    n = len(seq)
    entropies = [0.0] * n

    # bpp 矩阵（n+1 x n+1，1-based 索引）
    bpp = fc.bpp()
    # print('bpp:', bpp)
    for i in range(1, n+1):
        probs = []
        pair_sum = 0.0

        # i 与 j 配对的概率
        for j in range(1, n+1):
            if i == j:
                continue
            p = bpp[i][j]  
            if p > 1e-12:
                probs.append(p)
                pair_sum += p

        # 未配对概率
        pu = max(0.0, 1.0 - pair_sum)
        if pu > 1e-12:
            probs.append(pu)

        # 熵
        entropy = -sum(p * math.log(p, 2) for p in probs if p > 0)
        entropies[i-1] = entropy

    return entropies


def reverse_sequence(seq: str) -> str:
    """翻转序列"""
    return seq[::-1]

def append_bases(seq: str, num: int = 1, base: str = None) -> str:
    """
    在序列末尾追加若干碱基
    num: 追加数量
    base: 'U' 或 'A'，如果为 None 就随机选 U/A
    """
    if base is None:
        base = random.choice(["U", "A"])
    return seq + base * num


def selective_entropy_mutation(seq: str, threshold: float, num_mutations: int = None) -> str:
    """
    根据位置熵进行选择性突变
    seq: 原始序列
    threshold: 低于该阈值的位置不突变
    num_mutations: 可选，最大突变次数，None 表示所有高熵位置都可能突变
    """
    seq = list(seq)
    L = len(seq)
    # 找到高熵位置
    high_entropy_positions = []
    # 先计算整个序列的熵值
    entropy_list = positional_entropy("".join(seq))
    for i, base in enumerate(seq):
        H = entropy_list[i]  # 获取当前位置的熵值
        if H >= threshold:
            high_entropy_positions.append(i)
    
    # 如果指定了 num_mutations，随机选位置
    if num_mutations is not None and num_mutations < len(high_entropy_positions):
        high_entropy_positions = random.sample(high_entropy_positions, num_mutations)
    
    # 执行突变
    for pos in high_entropy_positions:
        old_base = seq[pos]
        choices = [b for b in BASES if b != old_base]
        seq[pos] = random.choice(choices)
    
    return "".join(seq)


def batch_entropy_mutation(sequences, threshold: float, num_mutations: int = None):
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

def negative_augment(seq: str, threshold: float, num_mutations: int = None) -> str:
    """
    根据位置熵进行选择性突变
    seq: 原始序列
    threshold: 低于该阈值的位置不突变
    num_mutations: 可选，最大突变次数，None 表示所有高熵位置都可能突变
    """
    seq = list(seq)
    L = len(seq)
    # 找到高熵位置
    high_entropy_positions = []
    # 先计算整个序列的熵值
    entropy_list = positional_entropy("".join(seq))
    for i, base in enumerate(seq):
        H = entropy_list[i]  # 获取当前位置的熵值
        if H < threshold:
            high_entropy_positions.append(i)
    
    # 如果指定了 num_mutations，随机选位置
    if num_mutations is not None and num_mutations < len(high_entropy_positions):
        high_entropy_positions = random.sample(high_entropy_positions, num_mutations)
    
    # 执行突变
    for pos in high_entropy_positions:
        old_base = seq[pos]
        choices = [b for b in BASES if b != old_base]
        seq[pos] = random.choice(choices)
    
    return "".join(seq)





def selective_entropy_mutation(
    seq: str,
    threshold: float = 0.5,
    num_mutations: int = None,
    mode: str = "fixed",
    invert: bool = False,
) -> str:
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

    # 计算整个序列的熵值
    entropy_list = positional_entropy("".join(seq))

    # 1. 选出候选突变位置
    candidate_positions = []

    if mode == "fixed":
        for i, H in enumerate(entropy_list):
            cond = (H >= threshold) if not invert else (H < threshold)
            if cond:
                candidate_positions.append(i)

    elif mode == "quantile":
        sorted_H = sorted(entropy_list)
        cutoff = sorted_H[int(len(sorted_H) * threshold)]  # 例如 threshold=0.75 -> top 25%
        for i, H in enumerate(entropy_list):
            cond = (H >= cutoff) if not invert else (H < cutoff)
            if cond:
                candidate_positions.append(i)

    elif mode == "probabilistic":
        H_max = max(entropy_list) if max(entropy_list) > 0 else 1.0
        for i, H in enumerate(entropy_list):
            prob = H / H_max if not invert else 1 - (H / H_max)
            if random.random() < prob:  # 按概率决定是否加入候选
                candidate_positions.append(i)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # 2. 如果设置了 num_mutations，随机采样
    if num_mutations is not None and num_mutations < len(candidate_positions):
        candidate_positions = random.sample(candidate_positions, num_mutations)

    # 3. 执行突变
    for pos in candidate_positions:
        old_base = seq[pos]
        choices = [b for b in BASES if b != old_base]
        seq[pos] = random.choice(choices)

    return "".join(seq)


class augmenter(object):
    def __init__(self, mode='reverse', append_num=3, append_base=None, entropy_threshold=0.75, num_mutations=None, entropy_mode="fixed"):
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
        # 判断输入是单条序列还是批次
        if isinstance(seqs, (list, tuple)):
            # 批次处理
            return [self._augment_one(seq) for seq in seqs]
        elif isinstance(seqs, str):
            # 单条序列
            return self._augment_one(seqs)
        else:
            raise TypeError("Input must be a string or a list/tuple of strings")

    def _augment_one(self, seq):
        # weak 模式下，每条序列独立随机选择 reverse 或 append
        if self.mode == 'weak':
            chosen_mode = random.choice(['reverse', 'append'])
        else:
            chosen_mode = self.mode

        if chosen_mode == 'reverse':
            return reverse_sequence(seq)
        elif chosen_mode == 'append':
            return append_bases(seq, self.append_num, self.append_base)
        elif chosen_mode == 'entropy_mutation':
            return selective_entropy_mutation(
                seq,
                threshold=self.entropy_threshold,
                num_mutations=self.num_mutations,
                mode=self.entropy_mode,
                invert=False  # 高熵突变
            )
        elif chosen_mode == 'negative':
            return selective_entropy_mutation(
                seq,
                threshold=self.entropy_threshold,
                num_mutations=self.num_mutations,
                mode=self.entropy_mode,
                invert=True  # 低熵突变
            )
        else:
            raise ValueError(f"Unknown augmentation mode: {chosen_mode}")

class augmenters(augmenter):
    def __init__(self, mode=None, append_num=3, append_base=None,
                 entropy_threshold=0.75, num_mutations=None,
                 entropy_mode="fixed"):
        super().__init__(mode, append_num, append_base,
                         entropy_threshold, num_mutations,
                         entropy_mode)
    
    def weak_augment(self, seqs):
        self.mode = 'weak'
        return self(seqs)
    
    def strong_augment(self, seqs):
        self.mode = 'entropy_mutation'
        return self(seqs)
    
    def negative_augment(self, seqs):
        self.mode = 'negative'
        return self(seqs)
    



if __name__ == "__main__":
        
    # === 测试数据 ===
    seq_batch = (
        'GCATCAAGACCCTGCGCATGGAGCCTTCTGCAACCACTCC',
        'CAGGAGGCTACTGTCCCTGGGC',
        'TTGGGGAGGGGCACTGGGCAGTGTAATTTACGAAAGCGAG',
        'AGCAACCU',
        'TCCCACGCATTCTCCACATCAGTTGAATGGTGTGGTCACTTCCAGTCCCGCAGGGCACACCCTTTCTGTCCTTCCGTCAC',
        'CACGGUACCACCAAGUCACACGUUGAACUCCAUGCAGCUG',
        'GGGAGAGGAGAGAACGUUCUACAGCGCCGGUGGGUGGGCAUAGGGUGGAUGCGCUGUCGAUCGAUCGAUCGAUG',
        'AGAGUCGCUGAUGGUAGACGCCGGCGGAUC',
        'TCGAATAGCCCCCCGCGTCCGTCTTCCTTTAGCGATCTATGCTCCTTTGTATGGTCGGGC',
        'CTTCTGCCCGCCTCCTTCCGAGCATTCGTCAGATAGGTGGCAAACAGTTATGGGAACGGGAGACGAGATAGGCGGACACT',
        'ACCAAAATCAACGCAAAGAGCGCGCCTGCACGTCACCTCA',
        'AAAAAAAAAAAAAAA',
        'UGGGGUAUCGCCAAAAGAAAGGCACCGGAUUCUGAUUCCGGAGGUCGAGAUUGUCGUCCUCGUACCCCAGCCA',
        'GGGAGAGCGGAAGCGUGCUGGGCCUGUCGUUCGCUGUCUUGCUACGUUACGUUACACGGUUGGCAUAACCCAGAGGUCGAUGGAUCCCCCC',
        'UCAUGGUGUCUUUCCACAGCUCUUCCCAUGAUCGCCCGG',
        'UAAGCUCUUUGGCUUAGCCCGACACGUUGAACUCCAGAGU',
    )

    # 翻转整个批次
    # aug = augmenter(mode='reverse')
    # reversed_batch = aug(seq_batch)
    # print(reversed_batch)

    # # 在每条序列尾部加 3 个 U
    # aug = augmenter(mode='append', append_num=3, append_base='U')
    # appended_batch = aug(seq_batch)
    # print(appended_batch)

    # # 熵突变整个批次
    # aug = augmenter(mode='entropy_mutation', entropy_threshold=0.4, num_mutations=2)
    # mutated_batch = aug(seq_batch)
    # print(mutated_batch)

    # aug = augmenter(mode='negative', entropy_threshold=0.4, num_mutations=2)
    # negative_batch = aug(seq_batch)
    # print(negative_batch)

    # augs = augmenters()
    # weak_augment = augs.weak_augment(seq_batch)
    # print(weak_augment)

    seq = "AUGCUAGCUAGC"

    # 固定阈值，高熵突变
    print(selective_entropy_mutation(seq, threshold=0.8, mode="fixed"))

    # 分位数，突变 top 25% 熵位点
    print(selective_entropy_mutation(seq, threshold=0.75, mode="quantile"))

    # 概率突变（熵越大越容易突变）
    print(selective_entropy_mutation(seq, mode="probabilistic"))

    # 反转逻辑：低熵突变
    print(selective_entropy_mutation(seq, threshold=0.8, mode="fixed", invert=True))


    
