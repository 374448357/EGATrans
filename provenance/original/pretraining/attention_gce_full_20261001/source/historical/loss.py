import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        # 预创建BCE损失函数实例以避免每次forward都重新创建
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, logits, targets):
        # 计算BCE损失
        bce = self.bce_loss(logits, targets)
        # 计算sigmoid概率
        p = torch.sigmoid(logits)
        # 计算pt值
        pt = targets * p + (1 - targets) * (1 - p)
        # 计算focal loss
        loss = self.alpha * (1 - pt) ** self.gamma * bce
        # 计算均值并确保返回标量
        return loss.mean()

class FocalLossCE(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(logits, targets)
        pt = torch.softmax(logits, dim=1)
        
        targets_one_hot = torch.zeros_like(pt, device=logits.device)
        targets_one_hot.scatter_(1, targets.unsqueeze(1), 1)
        
        pt = (pt * targets_one_hot).sum(dim=1)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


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


class WeightedMultiLossWithMain(nn.Module):
    """
    支持指定主损失的多损失平衡器
    主损失不会被平衡，保持原始值，而辅助损失会通过可学习参数进行加权
    """
    def __init__(self, num_losses, main_loss_idx=0):
        super().__init__()
        # 主损失索引，默认为第0个损失
        self.main_loss_idx = main_loss_idx
        # 为辅助损失（非主损失）创建可学习的权重参数
        self.num_losses = num_losses
        aux_loss_indices = [i for i in range(num_losses) if i != main_loss_idx]
        self.num_aux_losses = len(aux_loss_indices)
        self.aux_loss_indices = aux_loss_indices
        
        # 为辅助损失创建log(sigma^2)参数，初始化为0
        self.log_vars = nn.Parameter(torch.zeros(self.num_aux_losses))

    def forward(self, losses):
        """
        losses: list of individual loss scalars
        """
        # 确保损失数量与初始化时一致
        assert len(losses) == self.num_losses, f"Expected {self.num_losses} losses, got {len(losses)}"
        
        # 主损失保持不变
        total_loss = losses[self.main_loss_idx]
        
        # 对辅助损失应用权重
        for i, aux_idx in enumerate(self.aux_loss_indices):
            # 权重 = 1 / (2 * sigma^2)
            precision = torch.exp(-self.log_vars[i])
            # 只对辅助损失应用权重和正则化
            total_loss += precision * losses[aux_idx] + self.log_vars[i] * 0.5
        
        return total_loss


def get_loss(args):
    device = torch.device(f"cuda:{args.gpu_num}" if torch.cuda.is_available() else "cpu")
    if args.loss == 'BCE':
        return nn.BCEWithLogitsLoss()
    elif args.loss == 'CE':
        return nn.CrossEntropyLoss()
    elif args.loss == 'MSE':
        return nn.MSELoss()
    elif args.loss == 'BCEwhithweight':
        pos_weight = torch.tensor([3], device=device)
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    elif args.loss == 'Focal':
        return FocalLoss(alpha=args.focal_alpha, gamma=args.focal_gamma)
    elif args.loss == 'FocalCE':
        return FocalLossCE(alpha=args.focal_alpha, gamma=args.focal_gamma)
    
    else:
        raise ValueError(f"Unsupported loss type: {args.loss}")

class MMDLoss(nn.Module):
    def __init__(self, kernel_mul=2.0, kernel_num=5):
        super(MMDLoss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = None
    
    def guassian_kernel(self, source, target):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)
        
        total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0 - total1) ** 2).sum(2)
        
        if self.fix_sigma:
            bandwidth = self.fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)
        
        bandwidth /= self.kernel_mul ** (self.kernel_num // 2)
        bandwidth_list = [bandwidth * (self.kernel_mul ** i) for i in range(self.kernel_num)]
        
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
        return sum(kernel_val)
    
    def forward(self, source, target):
        batch_size = int(source.size()[0])
        kernels = self.guassian_kernel(source, target)
        XX = kernels[:batch_size, :batch_size]
        YY = kernels[batch_size:, batch_size:]
        XY = kernels[:batch_size, batch_size:]
        YX = kernels[batch_size:, :batch_size]
        
        loss = torch.mean(XX + YY - XY - YX)
        return loss

class DiversityLoss(nn.Module):
    def __init__(self, method='cosine'):
        super(DiversityLoss, self).__init__()
        self.method = method
    
    def forward(self, features1, features2):
        if self.method == 'cosine':
            # 余弦相似度：让两批数据的特征方向不同
            features1_norm = F.normalize(features1, p=2, dim=1)
            features2_norm = F.normalize(features2, p=2, dim=1)
            similarity = torch.matmul(features1_norm, features2_norm.t())
            # 最小化平均相似度（加上负号就是最大化差异）
            diversity_loss = torch.mean(torch.abs(similarity))
            
        elif self.method == 'distance':
            # 欧氏距离：让两批数据的特征空间位置远离
            dist_matrix = torch.cdist(features1, features2, p=2)
            # 最小化负距离（相当于最大化距离）
            diversity_loss = -torch.mean(dist_matrix)
            
        elif self.method == 'covariance':
            # 协方差差异：让两批数据的特征相关性降低
            cov1 = torch.cov(features1.t())
            cov2 = torch.cov(features2.t())
            diversity_loss = F.mse_loss(cov1, cov2)
            
        return diversity_loss
