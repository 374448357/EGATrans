import torch
from torch import nn
import torch.nn.functional as F

def contrastive_loss(z, z_pos_list, z_neg_list, temperature=0.5):
    """
    z: 原始样本表示 (batch, dim)
    z_pos_list: [z_w, z_s] 正样本增强 (list of tensors, each (batch, dim))
    z_neg_list: [z_n] 负样本增强 (list of tensors, each (batch, dim))
    """
    # 归一化
    z = F.normalize(z.mean(dim=0), dim=1)
    z_pos_list = [F.normalize(zp.mean(dim=0), dim=1) for zp in z_pos_list]
    z_neg_list = [F.normalize(zn.mean(dim=0), dim=1) for zn in z_neg_list]
    # print(z.shape, z_pos_list[0].shape, z_neg_list[0].shape)
    # 计算正样本相似度 (逐个求cos相似度)
    pos_sims = []
    for z_pos in z_pos_list:
        pos_sims.append(torch.exp(torch.sum(z * z_pos, dim=1) / temperature))
    pos_sim = torch.stack(pos_sims, dim=1).sum(dim=1)  # (batch,)

    # 计算负样本相似度
    neg_sims = []
    for z_neg in z_neg_list:
        neg_sims.append(torch.exp(torch.sum(z * z_neg, dim=1) / temperature))
    neg_sim = torch.stack(neg_sims, dim=1).sum(dim=1)  # (batch,)

    # InfoNCE
    loss = -torch.log(pos_sim / (pos_sim + neg_sim + 1e-8))
    return loss.mean()

class MultiLossUncertainty(nn.Module):
    def __init__(self, num_losses):
        super().__init__()
        # 每个 loss 对应一个 log(sigma^2)，初始化为 0
        self.log_vars = nn.Parameter(torch.zeros(num_losses))

    def forward(self, losses):
        """
        losses: list of individual loss scalars
        """
        weighted_losses = []
        for i, L in enumerate(losses):
            # 权重 = 1 / (2 * sigma^2)
            precision = torch.exp(-self.log_vars[i])
            weighted_losses.append(precision * L + self.log_vars[i] * 0.5)
        return sum(weighted_losses)
