# GitHub工作目录

[English](GITHUB_UPLOAD.md)

直接使用/public/home/yangxing/code/EGATrans/。保留原.git历史和origin；旧工作内容（含未提交修改、大文件）完整备份到Aptamer_Affinity/review下，不放在仓库内部。

仓库不含checkpoint、embedding、完整MD二进制或压缩包。.gitignore屏蔽后续误加权重/缓存；.gitattributes保持跨平台字节哈希。数据和预测表是有意保留的审稿复核材料。

您提交前可查看git status --short、git diff --stat，运行python checks/verify_repository.py。本轮没有git add、commit或push。旧模型文件会显示删除，但原版在Git历史和外部备份中仍然存在。
