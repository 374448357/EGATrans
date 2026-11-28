import torch
import torch.nn as nn
import torch.nn.functional as F

class GeneralizedCrossEntropyLoss(nn.Module):
    def __init__(self, q=0.7, eps=1e-8):
        super().__init__()
        self.q = q
        self.eps = eps  # 防止数值不稳定

    def forward(self, logits, labels):
        # logits: (batch_size, num_classes)
        # labels: (batch_size, )
        probs = F.softmax(logits, dim=-1)
        
        labels = labels.view(-1, 1)
        p_c = probs.gather(dim=1, index=labels).squeeze(1)  # 变为 (batch_size,)
        
        # 对概率进行裁剪以避免数值问题
        p_c = torch.clamp(p_c, min=self.eps, max=1.0 - self.eps)

        if self.q == 0:
            # 当 q=0 时，使用交叉熵损失
            loss = -torch.log(p_c)
        else:
            # 计算广义交叉熵
            p_c_q = torch.pow(p_c, self.q)
            loss = (1.0 - p_c_q) / self.q

        return loss.mean()


class GeneralizedCrossEntropyLossRegression(nn.Module):
    def __init__(self, q=0.7, eps=1e-8, loss_fn=None):
        super().__init__()
        self.q = q
        self.eps = eps  # 防止数值不稳定（如q接近0时）
        self.loss_fn = loss_fn

    def forward(self, pred, y_a, y_b, lam):
        # 计算绝对误差
        e = self.loss_fn(pred, y_a, y_b, lam)
        if self.q == 0:
            # 当 q=0 时，使用对数损失：log(1 + e)
            loss = torch.log1p(e)  # log1p(e) = log(1 + e)
        else:
            # 广义损失公式：( (1 + e)^q - 1 ) / q
            # 添加 eps 避免当 e=0 时的数值问题
            loss = (torch.pow(1 + e + self.eps, self.q) - 1) / self.q
        
        return loss.mean()