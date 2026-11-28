# MD代码和小体积数值证据

[English](README.md)

保留15组mdp/初速度种子、原运行/准备/PB映射修正代码，以及30030条RMSD、3030条逐帧能量分项。最小化体系、完整力场目录、轨迹和模拟二进制文件不放Git仓库；external_resources.json保留所需文件名及哈希。

安装GROMACS2025.1，分配独占GPU，指定外部资源目录：

```bash
python MD/run.py --apt 1 --rep 1 --resources /external/MD --output /new/apt1_rep01
```

默认只列命令，明确加--execute才模拟，并核对体系/力场哈希。外部资源需要systems/apt1..5及forcefield/amber99sb-ildn.ff。作者原来源是/public/home/yangxing/code/NAMatch/experment/MD/npt_repeats_20261104/，仅用于溯源，不冒称公开下载地址；之前review整理副本也仍保留这些资源。

流程为500ps NVT、2ns NPT、100ns NVT生产，310K，NPT为1bar/C-rescale，生产Nose–Hoover。每个候选3次独立初速度，详细以mdp为准。

已有数值可通过analysis独立复算，无需轨迹或体系。RMSD是蛋白骨架拟合后的RNA全原子偏移；能量为修正映射后的79.9–100ns、每次202帧，不含熵，SD按3次重复均值计算。CSV一致不等于重新计算坐标拟合或PB物理量。
