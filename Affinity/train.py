import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR

def calculate_iptm_weight(iptm):
    """根据 ipTM 范围计算权重
    
    Args:
        iptm: ipTM 值（可以是张量）
        
    Returns:
        计算后的权重
    """
    # 处理张量输入
    if isinstance(iptm, torch.Tensor):
        weight = torch.zeros_like(iptm)
        weight[iptm > 0.4] = 0.4
        weight[(iptm > 0.25) & (iptm <= 0.4)] = 0.25
        weight[iptm <= 0.25] = 0.1
        return weight
    else:
        # 处理标量输入
        if iptm > 0.4:
            return 0.4
        elif iptm > 0.25:
            return 0.25
        else:
            return 0.1  # 默认权重
import os, sys
import json
import pprint
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
import copy

from DataSets.dataset import get_dataloader_image, get_dataloader_pretrained_mutation, get_dataloader
from DataSets.bindingDB import get_bindingDB_dataloader
import metrics
from utils import get_parser,seed_everything,init_weights, compute_l2_loss, mixup_data_seq, mixup_criterion
from loss_myself import GeneralizedCrossEntropyLossRegression

onehot = 1
args = get_parser()
print("Arguments:")
for arg in vars(args):
    print(f"  {arg}: {getattr(args, arg)}")
seed_everything(args.seed)
epochs = args.epochs
data_dir = args.data_dir
lr = args.lr
batch_size = args.batch_size
l2loss = args.l2loss_ratio
warmup_epochs = args.warmup_epochs
save_dir = os.path.join(args.save_dir, 'seq_only_onehead_lossmyself')

model_name = 'transNet.pth'
device = torch.device(f"cuda:{args.gpu_num}" if torch.cuda.is_available() else
                       "cpu")
# device = torch.device("cpu")

if args.model_define == 'image_seq':
    from Network.image_seq_Affinity import transform_resnet, transform_seq, transform_seq_linear
model = transform_seq_linear()
model = model.to(device)
init_weights(model)
loss_fn = mixup_criterion
loss_fn = GeneralizedCrossEntropyLossRegression(loss_fn=mixup_criterion)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

pretrain_flag = args.pretrain_flag
# train_dataloader, test_dataloader = get_dataloader_image(f'{data_dir}/affinity_data.xlsx', 0.2, batch_size//2, args.esm_embedding_file, image_file=args.image_file)
train_dataloader, test_dataloader = get_dataloader(f'{data_dir}/affinity_data.xlsx', 0.2, 256, args.esm_embedding_file)
# muta_data_1700_iptm_gt_04.csv muta_data_1700_iptm_gt_025.csv
pretrain_dataloader, pretrain_dataloader_test = get_dataloader_pretrained_mutation(f'{data_dir}/{args.pretrain_file}',
                                                                                   0.1, batch_size, args.esm_embedding_file)

step1, step2 = len(train_dataloader), len(pretrain_dataloader)

step_pretrain = step2
step_train = step1
evaluations = {}
best_corr = 0
epochs_1 = int(epochs*0.3)

# 使用余弦学习率衰减
scheduler = CosineAnnealingLR(optimizer, T_max=epochs_1, eta_min=1e-6)
if pretrain_flag:
    best_pretrain_model = 0
    for epoch in range(epochs_1):
        model.train()
        # for step, (Protein_seq, smi_seq, Affinity_logP) in enumerate(pretrain_dataloader):
        pbar = tqdm(pretrain_dataloader, desc="Pre Training", total=len(pretrain_dataloader))
        for step, data in enumerate(pbar):
            optimizer.zero_grad()

            Protein_seq, smi_seq, Affinity_logP, ipTM = data
            if onehot:
                smi_seq = nn.functional.one_hot(smi_seq.long(), num_classes=6).float()

            Protein_seq, smi_seq, Affinity_logP, ipTM = (
                Protein_seq.to(device), smi_seq.to(device), Affinity_logP.to(device), ipTM.to(device))

            # output = model(Protein_seq, aptamer_seq=None, smi_seq=smi_seq)
            output,_ = model(Protein_seq, aptamer_seq=smi_seq)

            # 根据参数决定是否使用 ipTM 作为权重计算损失
            if args.use_iptm_weight:
                # 计算 ipTM 权重
                weight = calculate_iptm_weight(ipTM)
                loss = nn.MSELoss(reduction='none')(output.squeeze().float(), Affinity_logP.float())
                weighted_loss = (loss * weight).mean()
                loss_value = weighted_loss
            else:
                loss_value = nn.MSELoss()(output.squeeze().float(), Affinity_logP.float())
            l2_loss = compute_l2_loss(model, l2loss)
            # print(f'Epoch bindingDB [{epoch}/{epochs_1}], Step [{step}/{step2}], Loss: {loss_value.item():.4f}, l2_loss: {l2_loss.item():.4f}')
            pbar.set_postfix(epoch=f"{epoch}", lr=f"{optimizer.param_groups[0]['lr']}",
                             loss=f"{loss_value.item():.4f}, l2_loss: {l2_loss.item():.4f}")

            loss_value += l2_loss
            loss_value.backward()
            optimizer.step()
            scheduler.step()

        if epoch % 2 == 0:
            model.eval()
            outputs, targets = [], []
            with (torch.no_grad()):
                # for step, (Protein_seq, smi_seq, Affinity_logP) in enumerate(pretrain_dataloader_test):
                pbar = tqdm(pretrain_dataloader_test, desc="Pre Training", total=len(pretrain_dataloader_test))
                for step, data in enumerate(pbar):
                    Protein_seq, smi_seq, Affinity_logP, ipTM = data
                    if onehot:
                        smi_seq = nn.functional.one_hot(smi_seq.long(), num_classes=6).float()
                    Protein_seq, smi_seq, Affinity_logP = Protein_seq.to(device), smi_seq.to(device), Affinity_logP.to(device)
                    # output = model(Protein_seq, aptamer_seq=None, smi_seq=smi_seq)
                    output,_ = model(Protein_seq, aptamer_seq=smi_seq)

                    outputs.extend(output.detach().cpu().numpy())
                    targets.extend(Affinity_logP.detach().cpu().numpy())
                    # targets.extend(Affinity_logP.detach().cpu().numpy() - 5)
                outputs, targets = np.array(outputs).squeeze(), np.array(targets)

                evaluation = {
                    'epoch': epoch,
                    'c_index': metrics.c_index(targets, outputs),
                    'RMSE': metrics.RMSE(targets, outputs),
                    'MAE': metrics.MAE(targets, outputs),
                    'SD': metrics.SD(targets, outputs),
                    'CORR': metrics.CORR(targets, outputs),
                }
                pprint.pprint(evaluation)
                print(f'predict: {outputs[:10]}')
                print(f'target: {targets[:10]}')
            evaluations[epoch] = evaluation

        if best_corr < evaluation['CORR']:
            best_corr = evaluation['CORR']
            os.makedirs(os.path.join(save_dir, f'pretrain_{args.seed}'), exist_ok=True)
            save_model_path = os.path.join(save_dir, f'pretrain_{args.seed}',model_name)
            torch.save(model.state_dict(), save_model_path)
            print(f'best model saved to {save_model_path}')
        with open(os.path.join(save_dir, f'pretrain_{args.seed}', f'evaluation_pretrain_mutastion_{args.seed}.json'), 'w') as f:
            f.write(json.dumps(evaluations))
    # save_path = os.path.join(args.save_dir, f'pretrain_mutation_{args.seed}',model_name)
    # torch.save(model.state_dict(), save_path)
    # print(f'model saved to {save_path}')
state_dict_path = None
if not pretrain_flag:
    try:
        state_dict_path = os.path.join(save_dir, f'pretrain_{args.seed}', model_name)
        # state_dict_path = os.path.join(f'{args.save_dir}', model_name)
        model.load_state_dict(torch.load(state_dict_path))
        model.to(device)
        print(f'model loaded from {state_dict_path}')
    except (FileNotFoundError, RuntimeError) as e:
        print(f'Warning: Failed to load pretrained model: {e}')
        print('Initializing model from scratch...')
        init_weights(model)
        model.to(device)

# 为训练阶段重新初始化优化器和学习率
train_lr = 0.001  # 训练阶段的初始学习率
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
# 为训练阶段创建新的余弦学习率调度器
scheduler = CosineAnnealingLR(optimizer, T_max=5*epochs, eta_min=1e-6)
best_corr = 0
for epoch in range(5*epochs):
    model.train()
    # for step, (Protein_embedding, Aptamer_seq, Aptamer_image, Affinity_logP) in enumerate(train_dataloader):
    pbar = tqdm(train_dataloader, desc="Training", total=len(train_dataloader))
    for step, data in enumerate(pbar):
        Protein_embedding, Aptamer_seq, Affinity_logP = data
        if onehot:
            Aptamer_seq = nn.functional.one_hot(Aptamer_seq.long(), num_classes=6).float()
        # print(Protein_embedding, Aptamer_seq, Affinity_logP)
        # Affinity_logP = Affinity_logP - 5
        Protein_embedding, Aptamer_seq, Affinity_logP = (
            Protein_embedding.to(device), Aptamer_seq.to(device), Affinity_logP.to(device))
        # mixup
        mixed_Protein_embedding, mixed_Aptamer_seq, y_a, y_b, lam = \
            mixup_data_seq(Protein_embedding, Aptamer_seq, Affinity_logP)
        predict_,_  = model(mixed_Protein_embedding, mixed_Aptamer_seq)
        loss_value = loss_fn(predict_.squeeze(), y_a, y_b, lam)
        # 不使用mixup
        # output = model(Protein_embedding, aptamer_seq=Aptamer_seq, aptamer_image=Aptamer_image)
        # loss_value = loss_fn(output.squeeze().float(), Affinity_logP.float())

        l2_loss = compute_l2_loss(model, 1e-5)
        # print(f'Epoch Aptamer [{epoch}/{epochs}], Step [{step}/{step1}], Loss: {loss_value.item():.4f}, l2_loss: {l2_loss.item():.4f}')
        pbar.set_postfix(epoch=f"{epoch}", lr=f"{optimizer.param_groups[0]['lr']}",
                         loss=f"{loss_value.item():.4f}, l2_loss: {l2_loss.item():.4f}")
        loss_value += l2_loss
        optimizer.zero_grad()
        loss_value.backward()
        optimizer.step()
    scheduler.step()
    
    save_path = os.path.join(save_dir, f'train_{args.seed}')
    os.makedirs(save_path, exist_ok=True)

    if epoch % 2 == 0:
        model.eval()
        outputs, targets = [], []
        with torch.no_grad():
            for step, (Protein_embedding, Aptamer_seq, Affinity_logP) in enumerate(test_dataloader):
                Protein_embedding, Aptamer_seq, Affinity_logP = Protein_embedding.to(device), Aptamer_seq.to(device), Affinity_logP.to(device)
                if onehot:
                    Aptamer_seq = nn.functional.one_hot(Aptamer_seq.long(), num_classes=6).float()
                output,_ = model(Protein_embedding, aptamer_seq=Aptamer_seq)
                outputs.extend(output.detach().cpu().numpy())
                targets.extend(Affinity_logP.detach().cpu().numpy())
                # targets.extend(Affinity_logP.detach().cpu().numpy() - 5)
            outputs, targets = np.array(outputs).squeeze(), np.array(targets)

            evaluation = {
                'epoch': epoch,
                'c_index': metrics.c_index(targets, outputs),
                'RMSE': metrics.RMSE(targets, outputs),
                'MAE': metrics.MAE(targets, outputs),
                'SD': metrics.SD(targets, outputs),
                'CORR': metrics.CORR(targets, outputs),
            }
            pprint.pprint(evaluation)
            print(f'predict: {outputs[:10]}')
            print(f'target: {targets[:10]}')

            
            if evaluation['CORR'] > best_corr:
                save_model_path = os.path.join(save_path, model_name)
                torch.save(model.state_dict(), save_model_path)
        evaluations[epoch] = evaluation

with open(os.path.join(save_path, f'evaluation_{args.seed}.json'), 'w') as f:
    f.write(json.dumps(evaluations))

print('Success')



