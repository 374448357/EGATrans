# EGATrans - 蛋白质-适配体相互作用与亲和力预测

本项目用于蛋白质-适配体(protein-aptamer)的相互作用预测和亲和力预测。

## 项目结构

```
EGATrans/
├── Affinity/          # 亲和力预测模块
├── interaction/       # 相互作用预测模块
├── embedding/         # ESM2蛋白质编码
├── pretrain_data/     # 数据生成脚本
├── requirements.txt
└── README.md
```

## 快速开始

### 环境配置

```bash
pip install -r requirements.txt
```

### 1. 亲和力预测 (Affinity)

预测蛋白质-适配体复合物的结合亲和力数值。

```bash
cd Affinity
python train.py --data_dir <data_path> --epochs 100
```

### 2. 相互作用预测 (interaction)

预测蛋白质与适配体之间是否存在相互作用（二分类）。

```bash
cd interaction
python train.py --config config.yaml
```

### 3. 数据生成 (pretrain_data)

从PDB结构文件生成训练数据：

```bash
cd pretrain_data
python pdb_muta.py      # PDB突变处理
python cif2pdb.py       # CIF转PDB格式
python analysis.py      # 数据分析
```

### 4. 蛋白质编码 (embedding)

使用ESM2模型对蛋白质序列进行嵌入编码：

```bash
cd embedding
python esm_embedding.py              # 生成ESM嵌入
python esm_embeddings_to_pt.py       # 转换为PyTorch格式
```

## 依赖说明

- Python 3.8+
- PyTorch 1.10+
- ESM (Facebook蛋白质语言模型)
- BioPython
