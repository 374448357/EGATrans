# 环境和路径设置

[English](SETUP.md)

## 安装

在仓库根目录执行：

```bash
conda env create -f environment.yml
conda activate egatrans
export PYTHONNOUSERSITE=1
python -B checks/check_environment.py --scope model
```

已有独立 Python3.12 环境时：

```bash
python -m pip install -r requirements-model.txt -c constraints-tested.txt
```

只用现成特征运行MCTS，可换成 `requirements-mcts.txt`；只统计保存的预测，用 `requirements-analysis.txt`。ESM提取需完整model依赖。结构处理用 `requirements-structure.txt`，FoldX程序及辅助资源需另外取得；pip不安装FoldX、Chai或MD软件。

`constraints-tested.txt` 固定本轮检查实际观察到的主要包版本，包括配对的torch2.7.1/torchvision0.22.1，不是全依赖锁定文件，也不等于全新环境安装已验证。检查用服务器为Python3.12.12、CUDA12.6的torch构建，部分包来自用户目录，且缺少openpyxl。读Excel所需openpyxl已在依赖中声明。**只有装好独立完整环境后才设置 `PYTHONNOUSERSITE=1`**；旧混合环境依赖用户目录中的包，直接关闭会缺包。CPU检查不能证明GPU驱动兼容。

## 路径

示例从仓库根目录执行；sh脚本会相对自身定位代码，支持 `PYTHON` 指定解释器。外部资源由参数传入，输出使用新路径，建议放仓库外。

| 变量／参数 | 用途 |
|---|---|
| `PYTHON` | sh入口使用的Python解释器，可不设 |
| `OUT` | 新运行结果根目录 |
| `ESM_MODEL` | ESM2 t36/3B权重，旁边需有contact-regression配套文件 |
| `--features` | 主流程layer33的 `features.json` |
| `MCTS_CHECKPOINT` | 历史MCTS筛选模型，不是主流程折模型 |
| `MCTS_EMBEDDINGS` | MCTS layer36特征目录，以蛋白名保存pt |
| `--foldx`、`--foldx-workdir` | FoldX程序和辅助资源目录 |

`provenance/`、历史元数据和4个原始结构脚本里的作者绝对路径仅保留来源证据，新入口不依赖它们。结构操作使用[新wrapper](../pretrain_data/structure_tools/README_ZH.md)。机器专用配置放在Git忽略的 `local_config/`，不能把它当作公开仓库必需文件。

## 不训练的检查

```bash
python -B checks/verify_repository.py
python -B checks/test_mcts.py
python MCTS/run.py --help
python pretrain_data/structure_tools/run.py --help
```

MCTS的 `--dry-run` 还会验证输入hash和初始表；真正单轮推理单独验证。其他训练入口的dry-run只核查配置和接口，不代表重训完成。公共下载仍待交付的资源见[资源说明](AVAILABILITY_ZH.md)。
