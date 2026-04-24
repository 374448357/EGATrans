import argparse
import random
import numpy as np
import torch
import parser
import torch.nn.init as init

def seed_everything(seed=11):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def init_weights(model):
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                init.constant_(module.bias, 0)
        elif isinstance(module, torch.nn.Linear):
            init.xavier_normal_(module.weight)
            init.constant_(module.bias, 0)
        elif isinstance(module, torch.nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)

def compute_l2_loss(model, lambda_l2):
    l2_loss = 0.0
    for param in model.parameters():
        l2_loss += torch.norm(param, p=2) ** 2
    return lambda_l2 * l2_loss

def mixup_data(Protein_embedding, Aptamer_seq, Aptamer_image, y, alpha=1.0, use_cuda=True):
    if alpha > 0.:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.
    batch_size = Protein_embedding.size()[0]
    index = torch.randperm(batch_size).to(Protein_embedding.device)

    mixed_Protein_embedding = lam * Protein_embedding + (1 - lam) * Protein_embedding[index, :]
    mixed_Aptamer_seq = lam * Aptamer_seq + (1 - lam) * Aptamer_seq[index, :]
    mixed_Aptamer_image = lam * Aptamer_image + (1 - lam) * Aptamer_image[index, :]
    y_a, y_b = y.to(torch.float), y[index].to(torch.float)
    return mixed_Protein_embedding, mixed_Aptamer_seq, mixed_Aptamer_image, y_a, y_b, lam

def mixup_data_seq(Protein_embedding, Aptamer_seq, y, alpha=1.0, use_cuda=True):
    if alpha > 0.:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.
    batch_size = Protein_embedding.size()[0]
    index = torch.randperm(batch_size).to(Protein_embedding.device)

    mixed_Protein_embedding = lam * Protein_embedding + (1 - lam) * Protein_embedding[index, :]
    mixed_Aptamer_seq = lam * Aptamer_seq + (1 - lam) * Aptamer_seq[index, :]
    y_a, y_b = y.to(torch.float), y[index].to(torch.float)
    return mixed_Protein_embedding, mixed_Aptamer_seq, y_a, y_b, lam

def mixup_criterion(pred, y_a, y_b, lam):
    criterion = torch.nn.MSELoss(reduction='mean')
    loss = lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)
    return loss

def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('-Experment_name', type=str, default='test')
    parser.add_argument('-s', '--seed', type=int, default=3, help='random seed')
    parser.add_argument('--save_dir', type=str, default='./saved_models/')
    parser.add_argument('--data_dir', type=str, default='./DataSets/AffinityData/')
    parser.add_argument('--image_file', type=str, default='/data2/yx/Positional_entropy/')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--resnet', type=str, default='resnet18')
    parser.add_argument('--l2loss_ratio', type=float, default=1e-6)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--esm_embedding_file', type=str, default='/public/home/yangxing/embedding/ESM_Embeddings_32')
    parser.add_argument('--gpu_num','-g', type=int, default=0)
    parser.add_argument('--model_define', default='image_seq', type=str)
    parser.add_argument('--pretrain_flag', '-p', default=1, type=int)
    parser.add_argument('--pretrain_file', '-r', default='muta_data_1700_iptm_gt_04.csv', type=str)
    parser.add_argument('--use_iptm_weight', '-w', default=1, type=int, help='whether to use ipTM as loss weight')
    args = parser.parse_args()
    return args
