import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR
import numpy as np
import os, sys
import json
import pprint
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
import copy
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from DataSets.dataset import get_dataloader_image, get_dataloader_pretrained_mutation, get_dataloader
from DataSets.bindingDB import get_bindingDB_dataloader
import metrics
from utils import get_parser,seed_everything,init_weights, compute_l2_loss, mixup_data_seq, mixup_criterion
from loss_myself import GeneralizedCrossEntropyLossRegression

onehot = 1
args = get_parser()
print(args)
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
scheduler = LambdaLR(optimizer, lr_lambda=lambda epoch: (epoch+1) / warmup_epochs if epoch < warmup_epochs else 0.95 ** (epoch - warmup_epochs))

pretrain_flag = args.pretrain_flag
# train_dataloader, test_dataloader = get_dataloader_image(f'{data_dir}/affinity_data.xlsx', 0.2, batch_size//2, args.esm_embedding_file, image_file=args.image_file)
train_dataloader, test_dataloader = get_dataloader(f'{data_dir}/affinity_data.xlsx', 0.2, 256, args.esm_embedding_file)

pretrain_dataloader, pretrain_dataloader_test = get_dataloader_pretrained_mutation(f'{data_dir}/muta_data_1700.csv',
                                                                                   0.1, batch_size, args.esm_embedding_file)

step1, step2 = len(train_dataloader), len(pretrain_dataloader)

step_pretrain = step2
step_train = step1
evaluations = {}
best_corr = 0
epochs_1 = int(epochs*0.3)

state_dict_path = '/public/home/yangxing/code/Aptamer_Affinity/saved_models/seq_only_onehead_lossmyself/pretrain_7/transNet.pth'
model = transform_seq_linear()
model.load_state_dict(torch.load(state_dict_path, map_location=device))
model.eval()
model.to(device)
print(f'model loaded from {state_dict_path}')

model.eval()
outputs, targets = [], []
features = []
with torch.no_grad():
    for step, (Protein_embedding, Aptamer_seq, Affinity_logP) in enumerate(train_dataloader):
        Protein_embedding, Aptamer_seq, Affinity_logP = Protein_embedding.to(device), Aptamer_seq.to(device), Affinity_logP.to(device)
        if onehot:
            Aptamer_seq = nn.functional.one_hot(Aptamer_seq.long(), num_classes=6).float()
        output,feature = model(Protein_embedding, aptamer_seq=Aptamer_seq)
        outputs.extend(output.detach().cpu().numpy())
        targets.extend(Affinity_logP.detach().cpu().numpy())
        features.extend(feature.detach().cpu().numpy())

    for step, (Protein_embedding, Aptamer_seq, Affinity_logP) in enumerate(test_dataloader):
        Protein_embedding, Aptamer_seq, Affinity_logP = Protein_embedding.to(device), Aptamer_seq.to(device), Affinity_logP.to(device)
        if onehot:
            Aptamer_seq = nn.functional.one_hot(Aptamer_seq.long(), num_classes=6).float()
        output,feature = model(Protein_embedding, aptamer_seq=Aptamer_seq)
        features.extend(feature.detach().cpu().numpy())
        outputs.extend(output.detach().cpu().numpy())
        targets.extend(Affinity_logP.detach().cpu().numpy())

        # targets.extend(Affinity_logP.detach().cpu().numpy() - 5)
    outputs, targets = np.array(outputs).squeeze(), np.array(targets)
    features = np.array(features)
    print(features.shape)
    perplexitys = [5, 10, 15, 20, 25, 30]
    n_iters = [500, 1000, 1500, 2000]
    learning_rates = [100, 200, 300, 400]
    early_exaggerations = [8, 9, 10, 11, 12, 15]
    for perplexity in perplexitys:
        for n_iter in n_iters:
            for learning_rate in learning_rates:
                for early_exaggeration in early_exaggerations:
                    tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=n_iter, random_state=42, init='pca', learning_rate=learning_rate, early_exaggeration=early_exaggeration, )
                    features_2d = tsne.fit_transform(features)

                    import matplotlib.colors as mcolors
                    # 绘制散点图，使用 targets 数值来设置颜色，并采用 "viridis" 渐变色图
                    print(targets.max(), targets.min())
                    plt.figure(figsize=(8, 6))
                    norm = mcolors.Normalize(vmin=4, vmax=10)
                    scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=targets, cmap='jet', norm=norm, alpha=0.7)
                    plt.title("t-SNE Visualization of Features")
                    plt.xlabel("Component 1")
                    plt.ylabel("Component 2")

                    # 添加颜色条以显示对应的 target 数值范围
                    plt.colorbar(scatter, label='Target Values')

                    # 保存图片到当前工作目录，dpi=300 表示高分辨率，bbox_inches='tight' 保证布局紧凑
                    plt.savefig(f"./tsne/pretrain_perplexity{perplexity}_n_iter{n_iter}_learning_rate{learning_rate}_early_exaggeration{early_exaggeration}.png", dpi=300, bbox_inches='tight')

                    # 显示图片
                    plt.show()

print('Success')


