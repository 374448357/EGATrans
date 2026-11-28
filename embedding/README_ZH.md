# embedding计算

[English](README.md)

当前输入是蛋白ESM2逐残基特征，以及aptamer单链的6通道one-hot；不需要RNA语言模型权重。编码A1/T2/C3/G4/U5/未知0，不能擅自将T改为U。

`proteins.csv`含283种下游蛋白。模型固定esm2_t36_3B_UR50D，第33层、2560维、float32/eval，去掉BOS/EOS；历史提取最多1022残基，完整蛋白序列的SHA256仍作为key。这与回归数据的1400残基纳入上限不同。

从ESM官方仓库取得模型及同名contact-regression伴随文件，哈希见`config.json`。本包不附大模型权重或embedding缓存。执行根目录英文README中的`embedding/compute.py`命令即可逐蛋白生成特征和索引；`--dry-run`不加载模型。CPU可用但较慢，本轮没有实测其耗时。

当前提取入口为`compute.py`，模型设置见`config.json`。不同PyTorch版本可能改变序列化哈希，重新计算后需数值核验，不承诺天然逐字节相同。
