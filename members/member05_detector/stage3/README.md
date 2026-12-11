# Stage 3 六类零件检测器

发布版本 `original_v4_20261202/mobilesam-agreement+IoS`。YOLOv8n 提供候选框，MobileSAM 分割零件，DINOv2 实物模板和轮廓核验结果一致时改判，最后按原始类别用 SAHI 去重。

从仓库根目录进入本目录，在 Python 3.11 环境中运行：

```sh
python -m pip install -r requirements.txt
python download_assets.py
python server.py
```

浏览器打开 http://127.0.0.1:8768/，选择本地照片或摄像头。命令行用 `python adapters.py 照片.jpg`，返回原图坐标、类别、原检测分数和六个计数，依次为目录外、长螺钉、粗螺钉、细螺钉、螺母、垫圈。

首次安装会下载并核对五个文件的 SHA-256。项目的 YOLO 权重、训练模板和含上游许可的 DINOv2 源码快照随 [GitHub Release](https://github.com/ZhenyuXu0724/huoyan-jinjing/releases/tag/stage3-detector-v1) 提供。MobileSAM 和 DINOv2 预训练权重从作者的发布地址获取，锁定哈希见 [下载脚本](download_assets.py)。

使用原 v4 的 249 张训练图建库，34 张验证图校准，30 张原测试图复跑。六类计数全对从 17/30 升至 26/30，含干扰件图中逐件定位正确且零误报从 3/14 升至 12/14，两项同时达标从 2/14 升至 12/14。目录外件检出 39/41，有 4 个误报。该测试集参与过方案选择，复跑验证可重复性。[九组消融](ablation.csv)
