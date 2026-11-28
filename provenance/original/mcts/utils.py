import argparse
import random
import numpy as np
import torch
import torch.nn.init as init
import inspect
import logging
import os,sys

def seed_everything(seed=42):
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
            if module.bias is not None:
                init.constant_(module.bias, 0)
        elif isinstance(module, torch.nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)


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


def log_source_code(logger):
    """记录当前脚本及其导入的本地模块的源代码"""
    
    # 设置日志格式
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
    
    # 记录主脚本代码
    main_script = sys.argv[0]
    logger.info(f"=== 开始记录源代码 ===")
    logger.info(f"主脚本: {main_script}")
    
    try:
        with open(main_script, 'r') as f:
            code = f.read()
        logger.info(f"\n### {main_script} 内容 ###\n{code}\n")
    except Exception as e:
        logger.error(f"无法读取主脚本: {e}")
    
    # 记录所有已导入的本地模块
    for name, module in sys.modules.items():
        # 只关注有文件路径的模块（排除内置模块）
        if hasattr(module, '__file__') and module.__file__:
            # 只关注当前目录下的模块（根据实际情况调整条件）
            if os.path.abspath(module.__file__).startswith(os.getcwd()):
                try:
                    with open(module.__file__, 'r') as f:
                        code = f.read()
                    logger.info(f"\n### {name} 模块内容 ({module.__file__}) ###\n{code}\n")
                except Exception as e:
                    logger.warning(f"无法读取模块 {name} 的源代码: {e}")


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # 按 float32 (4 bytes) 计算
    total_size_mb = total_params * 4 / (1024 ** 2)
    trainable_size_mb = trainable_params * 4 / (1024 ** 2)

    print(f"Total parameters: {total_params:,} ({total_size_mb:.2f} MB)")
    print(f"Trainable parameters: {trainable_params:,} ({trainable_size_mb:.2f} MB)")
    if total_size_mb > 1024:
        print(f"≈ {total_size_mb / 1024:.2f} GB total")
    if trainable_size_mb > 1024:
        print(f"≈ {trainable_size_mb / 1024:.2f} GB trainable")

    return total_params, trainable_params
  

def print_all_local_code(main_file=None):
    """
    打印 main.py 及项目目录下所有本地模块源码
    """
    # 项目根目录（main.py 所在目录）if main_file is None:
    if main_file is None:
        main_file = sys.argv[0]  # main.py 的路径
    project_root = os.path.dirname(os.path.abspath(main_file))
    print(f"Project root: {project_root}")
    # 打印 main 文件
    print(f"===== {main_file} =====")
    with open(main_file, "r", encoding="utf-8") as f:
        print(f.read())

    # 遍历已 import 模块
    for name, mod in sys.modules.items():
        if mod and hasattr(mod, "__file__"):
            path = mod.__file__
            if path and path.endswith(".py"):
                # 只打印项目目录下的模块
                try:
                    if os.path.commonpath([project_root, path]) == project_root:
                        print(f"\n===== {path} =====")
                        with open(path, "r", encoding="utf-8") as f:
                            print(f.read())
                except Exception as e:
                    print(f"跳过 {name}: {e}")


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('-Experment_name','-e',  type=str, default='test')
    parser.add_argument('-s', '--seed', type=int, default=9, help='random seed')
    parser.add_argument('--save_dir', type=str, default='/public/home/yangxing/code/NAMatch/saved_model')
    parser.add_argument('--save_model_dir', type=str, default='/public/home/yangxing/code/NAMatch/saved_model/DualSeqAttentionDecoder', help='Directory to save model')
    parser.add_argument('--data_dir', type=str, default='/public/home/yangxing/code/NAMatch/data')
    parser.add_argument('--esm_embedding_file', type=str, default='/public/home/yangxing/code/NAMatch/data/protein_embedding')

    # train
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--weight_decay', type=float, default=1e-8)
    parser.add_argument('--warmup_ratio', type=float, default=0.1)
    parser.add_argument('--patience', default=30, type=int)

    # model
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--num_classes', type=int, default=1)
    parser.add_argument('--num_encoder_layers', type=int, default=3)
    parser.add_argument('--num_decoder_layers', type=int, default=3)

    # loss
    parser.add_argument('--loss', type=str, default='BCE', choices=['BCE', 'Focal', 'MSE','BCEwhithweight', 'CE', 'FocalCE'])
    parser.add_argument('--use_mixup', action='store_true', default=False, help='Use mixup data augmentation')
    parser.add_argument('--focal_alpha', type=float, default=0.25)
    parser.add_argument('--focal_gamma', type=float, default=2.0)

    parser.add_argument('--gpu_num','-g', type=int, default=0)
    parser.add_argument('--pretrain_flag', '-p', default=1, type=int)

    # muta
    parser.add_argument('--max_num_mutations', type=int, default=3)
    parser.add_argument('--entropy_mode', type=str, default='probabilistic', choices=['probabilistic', 'fixed', 'quantile'])
    parser.add_argument('--entropy_threshold', type=float, default=0.75)

    # semi
    parser.add_argument('--semi_type', type=str, default='pseudou', choices=['pseudou', 'ema', 'ppi'])
    parser.add_argument('--pseudo_update_interval', type=int, default=5)  
    parser.add_argument('--pseudo_threshold', type=float, default=0.95)
    parser.add_argument('--pseudo_weight', type=float, default=0.1, help='Weight for pseudo-label loss')
    parser.add_argument('--warmup_epochs', type=int, default=60, help='Number of warmup epochs before pseudo-labeling')
    parser.add_argument('--disable_semi_training', action='store_true', help='Disable semi-supervised training, only use labeled data')
    parser.add_argument('--unlabeled_data_file', type=str, default='/public/home/yangxing/code/NAMatch/data/unlabeled_aptamer_sequences.txt')
    parser.add_argument('--unlabelRatio', type=float, default=0.5)
    parser.add_argument('--balance', type=bool, default=True)
    
    # GMM
    parser.add_argument('--num_clusters', type=int, default=8)

    # 训练技巧相关参数
    parser.add_argument('--use_data_augmentation', type=bool, default=True, help='Enable data augmentation')
    parser.add_argument('--use_weak_augmentation', type=bool, default=True, help='Enable weak data augmentation')
    parser.add_argument('--use_strong_augmentation', type=bool, default=True, help='Enable strong data augmentation')
    parser.add_argument('--use_negative_augmentation', type=bool, default=True, help='Enable negative data augmentation')
    parser.add_argument('--use_consistency_loss', type=bool, default=True, help='Enable consistency loss')
    parser.add_argument('--consistency_loss_weight', type=float, default=0.1, help='Weight for consistency loss')
    parser.add_argument('--negative_loss_weight', type=float, default=0.1, help='Weight for negative loss')
    parser.add_argument('--negative_margin', type=float, default=0.1, help='Margin for negative sample loss')
    parser.add_argument('--use_contrastive_loss', type=bool, default=False, help='Enable contrastive loss')
    parser.add_argument('--contrastive_loss_weight', type=float, default=0.1, help='Weight for contrastive loss')
    parser.add_argument('--contrastive_target', type=str, default='output', choices=['output', 'encoder', 'decoder'], help='Target for contrastive loss')
    
    # 优化器和学习率调度器
    parser.add_argument('--optimizer', type=str, default='SGD', choices=['SGD', 'Adam'], help='Optimizer type')
    parser.add_argument('--momentum', type=float, default=0.9, help='Momentum for SGD optimizer')
    parser.add_argument('--use_scheduler', type=bool, default=True, help='Enable learning rate scheduler')
    parser.add_argument('--scheduler_type', type=str, default='cosine_with_warmup', choices=['cosine_with_warmup', 'step', 'cosine'], help='Scheduler type')
    parser.add_argument('--scheduler_step_per_batch', type=bool, default=True, help='Update scheduler per batch instead of per epoch')
    parser.add_argument('--step_size', type=int, default=50, help='Step size for StepLR scheduler')
    parser.add_argument('--gamma', type=float, default=0.1, help='Gamma for StepLR scheduler')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='Minimum learning rate')
    
    # 训练技巧
    parser.add_argument('--use_gradient_clipping', type=bool, default=False, help='Enable gradient clipping')
    parser.add_argument('--max_grad_norm', type=float, default=1.0, help='Maximum gradient norm for clipping')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1, help='Number of steps for gradient accumulation')
    parser.add_argument('--use_amp', type=bool, default=False, help='Enable automatic mixed precision training')
    
    # 损失函数配置
    parser.add_argument('--use_main_loss', type=bool, default=True, help='Use main loss mode')
    parser.add_argument('--main_loss_idx', type=int, default=0, help='Main loss index')
    parser.add_argument('--use_aux_loss_clamp', type=bool, default=False, help='Enable auxiliary loss clamping')
    parser.add_argument('--aux_loss_max_ratio', type=float, default=0.5, help='Maximum ratio for auxiliary losses')
    
    # 内存管理
    parser.add_argument('--clear_cache_per_epoch', type=bool, default=True, help='Clear CUDA cache after each epoch')
    parser.add_argument('--clear_cache_per_batch', type=bool, default=False, help='Clear CUDA cache after each batch')
    
    # 模型选择
    parser.add_argument('--model_type', type=str, default='mlp', choices=['transformer', 'mamba', 'mlp'], help='Model type')
    
    # 早停和保存
    parser.add_argument('--early_stopping_metric', type=str, default='auc', choices=['auc', 'accuracy', 'f1', 'mcc'], help='Metric for early stopping')
    parser.add_argument('--save_best_model', type=bool, default=True, help='Save best model')
    parser.add_argument('--model_save_path', type=str, default='saved_model/best_model.pt', help='Path to save best model')
    
    # 数据加载
    parser.add_argument('--balance_data', type=bool, default=True, help='Balance training data')
    parser.add_argument('--resample_flag', type=bool, default=False, help='Enable resampling')
    args = parser.parse_args()

    print('all args:')
    for k, v in vars(args).items():
        print(f"{k}: {v}")

    return args
