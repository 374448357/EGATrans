import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR, StepLR
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, matthews_corrcoef, confusion_matrix
from tqdm import tqdm
import math
import os, sys
from DataSet.data import get_dataloader_seq, seq_to_onehot
from DataSet.augments import augmenters 
from module.test_model import DualSeqTransformer, DualSeqAttentionDecoder
from module.aptanet import DualSeqMLP
from loss import get_loss, contrastive_loss, MultiLossUncertainty
from utils import seed_everything, get_parser, init_weights, print_all_local_code

def train_one_epoch(args, model, dataloader, optimizer, criterion, scheduler, augmenters, device, loss_balancer):
    model.train()
    total_loss = 0.0
    # for batch in dataloader:
    progress_bar = tqdm(enumerate(dataloader), total=len(dataloader), desc="Training", leave=False)
    for batch_idx, batch in progress_bar:
        protein_embedding, aptamer_seq, protein_seq, labels = batch
        protein_embedding = protein_embedding.to(device)
        if args.loss in ['BCE', 'BCEwhithweight', 'Focal']:
            labels = labels.float().unsqueeze(1).to(device)
        elif args.loss in ['CE', 'FocalCE']:
            labels = labels.long().to(device)
        # forward
        aptamer_seq_onehot = seq_to_onehot(aptamer_seq).to(device)
        outputs, enc_aptamer, dec_out = model(aptamer_seq_onehot, protein_embedding)
        loss_sup = criterion(outputs, labels)

         ############### augment part #################
        aptamer_seq_aug_weak = augmenters.weak_augment(aptamer_seq)
        aptamer_seq_aug_weak = seq_to_onehot(aptamer_seq_aug_weak).to(device)
        outputs_aug_weak, enc_aptamer_weak, dec_out_weak = model(aptamer_seq_aug_weak, protein_embedding)
        loss_weak = criterion(outputs_aug_weak, labels)

        aptamer_seq_aug_strong = augmenters.strong_augment(aptamer_seq)        
        aptamer_seq_aug_strong = seq_to_onehot(aptamer_seq_aug_strong).to(device)
        outputs_aug_strong, enc_aptamer_strong, dec_out_strong = model(aptamer_seq_aug_strong, protein_embedding)
        loss_strong = criterion(outputs_aug_strong, labels)

        aptamer_seq_aug_negative = augmenters.negative_augment(aptamer_seq)
        aptamer_seq_aug_negative = seq_to_onehot(aptamer_seq_aug_negative).to(device)
        outputs_aug_negative, enc_aptamer_negative, dec_out_negative = model(aptamer_seq_aug_negative, protein_embedding)

        loss_consistency = F.mse_loss(torch.sigmoid(outputs_aug_weak), torch.sigmoid(outputs_aug_strong))
        margin = 0.3
        dist_neg = F.mse_loss(torch.sigmoid(outputs), torch.sigmoid(outputs_aug_negative), reduction="none").mean(1)
        loss_neg = torch.clamp(margin - dist_neg, min=0).mean()
        # loss_aug = loss_consistency + loss_neg

        # loss_contrast = contrastive_loss(outputs, [outputs_aug_weak, outputs_aug_strong], [outputs_aug_negative], temperature=0.07)
        loss_contrast = contrastive_loss(enc_aptamer, [enc_aptamer_weak, enc_aptamer_strong], [enc_aptamer_negative], temperature=0.07)
        # loss_contrast = contrastive_loss(dec_out, [dec_out_weak, dec_out_strong], [dec_out_negative], temperature=0.07)

        losses = [loss_sup, loss_weak, loss_strong, loss_consistency, loss_neg]
        loss = loss_balancer(losses)
        # print('outputs', outputs)
        # print('labels', labels)

        # aux_loss = loss_consistency + loss_neg + loss_contrast
        # aux_loss = torch.clamp(aux_loss, max=loss_sup.item() * 0.5)  # 不超过主 loss 的 50%
        # loss = loss_sup + 0.1 * aux_loss
        # loss = loss_sup + 0.01 * loss_contrast
        # backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        current_lr = optimizer.param_groups[0]["lr"]
        progress_bar.set_postfix({
            "batch": f"{batch_idx+1}/{len(dataloader)}",
            "loss": f"{loss.item():.4f}",
            "loss_sup" : f"{loss_sup.item():.4f}",
            "lr": f"{current_lr:.6f}",
        })
    return total_loss / len(dataloader)

def evaluate(args, model, dataloader, device):
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for batch in dataloader:
            protein_embedding, aptamer_seq, protein_seq, labels = batch
            protein_embedding = protein_embedding.to(device)

            aptamer_seq_onehot = seq_to_onehot(aptamer_seq).to(device)
            outputs, _, _ = model(aptamer_seq_onehot, protein_embedding)  # raw logits

            if args.loss in ['BCE', 'BCEwhithweight', 'Focal']:
                labels = labels.float().unsqueeze(1).to(device)
                probs = torch.sigmoid(outputs)  # 转换为概率
                preds = probs > 0.5  # 二分类阈值0.5
            elif args.loss in ['CE', 'FocalCE']:
                labels = labels.long().to(device)
                probs = torch.softmax(outputs, dim=1)[:, 1]
                preds = torch.argmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())  # 0/1

    acc = accuracy_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs)
    cm = confusion_matrix(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    mcc = matthews_corrcoef(all_labels, all_preds)
    # print('pred :', all_preds[:10], 'label', all_labels[:10])
    return {"accuracy": acc, "auc": auc, "f1": f1, "mcc": mcc, "confusion_matrix": cm}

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

def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, min_lr=1e-6):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        # cosine decay
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(min_lr / args.lr, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)


if __name__ == '__main__':
    print_all_local_code()
    args = get_parser()
    seed_everything(args.seed)

    train_dataloader, test_dataloader = get_dataloader_seq(f'{args.data_dir}/aptamerbase.xlsx', batch_size=args.batch_size, esm_embedding_file=args.esm_embedding_file, 
                                                            balance=True, resample_flag=False)
    device = torch.device(f"cuda:{args.gpu_num}" if torch.cuda.is_available() else "cpu")
    # model = DualSeqTransformer(num_classes=args.num_classes, d_model=args.hidden_dim).to(device)
    model = DualSeqAttentionDecoder(num_classes=args.num_classes, d_model=args.hidden_dim).to(device)
    # model = DualSeqMLP(num_classes=args.num_classes, hidden_dim=args.hidden_dim).to(device)
    model_path = f"{args.save_model_dir}/{args.seed}/best_model.pt"
    if os.path.exists(model_path):
        print(f"Loading existing model from {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        init_weights(model)

    criterion = get_loss(args)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,)
    # optimizer = optim.SGD(model.parameters(), lr=args.lr)
    
    num_training_steps = len(train_dataloader) * args.epochs
    num_warmup_steps = int(args.warmup_ratio * num_training_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    # scheduler = StepLR(optimizer, step_size=10, gamma=0.1)
    # scheduler = None
    # print(model)  # 打印模型结构
    count_parameters(model)
    augs = augmenters(entropy_mode="probabilistic", num_mutations=3) # probabilistic quantile fixed
    loss_balancer = MultiLossUncertainty(num_losses=5).to(device)
    os.makedirs(f"{args.save_model_dir}/{args.seed}", exist_ok=True)

    epochs = args.epochs
    best_loss = float('inf')
    best_epoch = 0
    patience = args.patience
    no_improve = 0

    for epoch in range(epochs):
        train_loss = train_one_epoch(args, model, train_dataloader, optimizer, criterion, scheduler, augs, device, loss_balancer)
        torch.cuda.empty_cache()
        metrics  = evaluate(args, model, test_dataloader, device)
        print(f"Epoch [{epoch+1}/{epochs}] "
          f"Train Loss: {train_loss:.4f} | "
          f"Acc: {metrics['accuracy']:.4f} | AUC: {metrics['auc']:.4f} | "
          f"F1: {metrics['f1']:.4f} | MCC: {metrics['mcc']:.4f}")
        torch.cuda.empty_cache()
        # Early stopping / save best model
        if epoch >= args.warmup_ratio*args.epochs:
            if train_loss < best_loss:
                best_loss = train_loss
                best_epoch = epoch + 1
            # if metrics['auc'] > best_auc:
            #     best_auc = metrics['auc']
                torch.save(model.state_dict(), f"{args.save_model_dir}/{args.seed}/best_model.pt")
                print(f"Best Train Loss: {best_loss:.4f} at Epoch {best_epoch}")
                no_improve = 0
            else:
                no_improve += 1
                if (no_improve >= patience) :
                    print(f"Early stopping triggered. Best epoch: {best_epoch}")
                    break
    