# ConvertGS · Sparse Adam

用训练照片和相机，对免排序加权求和渲染（WSR）的高斯模型做逐场景微调。输入可用原版 3DGS PLY 或已转换的 WSR PLY。单独运行 Adam 无需预训练网络。输出与 [sort-free-gs](https://github.com/LiYukeee/sort-free-gs) 的 79 字段 PLY 兼容。

[快速运行](#快速运行) · [更新公式与 CUDA 实现](convertgs/adam/) · [全像素对照](convertgs/full/) · [计时与评分说明](results/) · [逐景 CSV](results/classic15.csv) · [逐次计时 CSV](results/timing.csv) · [J6 与 R69 仓库](https://github.com/Schordinger-Ronin/ConvertGS-J6-R69)

## 经典 15 景对比

**等计算时间**下，稀疏 Adam 从 J6 的 25.8088 dB 提高到 **27.1458 dB**，平均高于冻结 R69 0.6004 dB，15 景中有 11 景高于 R69。相对原版 3DGS，平均 PSNR 提高 0.3784 dB，SSIM 和 LPIPS 仍略逊。

**等更新步数**下，每景都做 3,584 次 Adam 更新。每个 2×2 网格只采一个像素，平均计算时间从 18.14 秒降至 **8.91 秒**，平均 PSNR 降低 0.0025 dB。补测中，稀疏组在 15 景的 LPIPS 均高于全像素组，均值由 0.2759 升至 0.2781（+0.0022，越低越好）。

### 画质与耗时均值

RTX 5080，单位为秒/景。J6 从原版 3DGS 成品开始。其余四条路线各自从同一份 J6 开始。**R69 的五轮网络推理不等于五步 Adam**，它只参加等时对照。

| 方法 | 步数或轮数 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 高斯数 | 阶段计算 | 阶段合计¹ | 含 J6 计算 / 合计¹ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原版 3DGS | 30,000 步 | 26.7674 | 0.8332 | 0.2664 | 2,926,101 | 927.92 | 1301.60 | — |
| Stage 1 · J6 | 4 轮校准 | 25.8088 | 0.8022 | 0.3066 | 1,000,000 | 8.61 | 10.73 | 8.61 / 10.73 |
| Stage 2 · R69 | 5 轮 | 26.5454 | 0.8129 | 0.2969 | 1,000,000 | 23.78 | 29.90 | 32.39 / 40.62 |
| **稀疏 Adam · 等时** | 9,697.9 步 | 27.1458 | 0.8327 | 0.2721 | 1,000,000 | 23.75 | 29.88 | 32.36 / 40.60 |
| Adam · 全像素 | 3,584 步 | 26.8988 | 0.8308 | 0.2759 | 1,000,000 | 18.14 | 21.89 | 26.75 / 32.62 |
| 稀疏 Adam · ¼ 像素 | 3,584 步 | 26.8964 | 0.8290 | 0.2781 | 1,000,000 | 8.91 | 12.66 | 17.52 / 23.38 |

**两种 3,584 步方案的 LPIPS 来自单独复现。** 原实验未记录 LPIPS，也未保留评分用的模型。两组各按原设置复现一次，使用相同的 481 张留出图和 VGG v0.1 评分。表中 PSNR、SSIM 和耗时仍取原记录。[同批复现的三项指标](results/lpips3584_views.csv)

¹ **阶段合计的终点不同。** 3DGS 取训练日志累计时间，J6 包含原 PLY 的读入和 J6 写出。等时两组按输入准备、检查、计算和结果传回 CPU 分项相加。等步两组仅记录输入准备和计算到 GPU 输出。后四组均未计最终 PLY 写盘，无法从原记录恢复完整的进程总耗时。含 J6 列将 J6 与后续阶段相加，排除上游 30,000 步训练。破折号表示未测量或不适用。

### 逐景对照

每格第一行是 **PSNR（dB）**，第二行是 **计算 / 阶段合计（秒）**。等时 Adam 另列实际步数，两列 3,584 步结果另列补测 LPIPS。最右列为等时配对脚本从准备到评分的实测秒数，包含两种方法和所有试跑。按原版 3DGS 高斯数升序排列。

| 场景 | 原版 3DGS<br>30k | Stage 1<br>J6 | Stage 2<br>R69 | 稀疏 Adam<br>等时 | 全像素<br>3,584 步 | ¼ 像素<br>3,584 步 | 配对脚本<br>总秒数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 21.8396<br>448.09 / 586.63 | 20.7315<br>7.68 / 8.56 | 21.6526<br>23.31 / 25.28 | **22.2287**<br>23.15 / 25.13<br>10,353 步 | 21.8447<br>13.94 / 15.29<br>LPIPS 0.25309 | 21.8800<br>8.59 / 9.94<br>LPIPS 0.25621 | 211.89 |
| Counter | 28.9901<br>936.75 / 1102.34 | 27.9848<br>10.22 / 11.66 | 28.7830<br>27.78 / 31.93 | **29.8859**<br>27.73 / 31.89<br>8,511 步 | 29.4736<br>26.38 / 29.76<br>LPIPS 0.26102 | 29.4634<br>12.02 / 15.40<br>LPIPS 0.26186 | 266.22 |
| Bonsai | 32.2634<br>814.78 / 991.82 | 30.1915<br>8.57 / 10.03 | 31.2782<br>27.89 / 32.25 | **33.2606**<br>27.88 / 32.25<br>10,122 步 | 32.5051<br>22.68 / 26.05<br>LPIPS 0.25982 | 32.4885<br>10.06 / 13.44<br>LPIPS 0.25985 | 272.08 |
| Room | 31.4272<br>952.32 / 1150.53 | 30.5582<br>9.42 / 10.89 | 31.0958<br>31.76 / 36.67 | **31.6735**<br>31.70 / 36.61<br>11,182 步 | 31.3471<br>25.43 / 29.76<br>LPIPS 0.28831 | 31.3507<br>10.27 / 14.59<br>LPIPS 0.28942 | 215.16 |
| Kitchen | 31.4487<br>1109.09 / 1355.41 | 29.7372<br>11.10 / 13.47 | 30.8164<br>35.10 / 40.66 | **31.9484**<br>35.10 / 40.66<br>7,748 步 | 31.6774<br>30.83 / 35.91<br>LPIPS 0.15580 | 31.6526<br>16.34 / 21.42<br>LPIPS 0.15663 | 339.36 |
| Playground | 25.2170<br>1090.43 / 1383.14 | 24.3765<br>9.54 / 11.30 | 25.4182<br>28.45 / 37.77 | **26.3343**<br>28.44 / 37.79<br>10,586 步 | 25.8785<br>21.65 / 32.54<br>LPIPS 0.27963 | 25.8563<br>9.77 / 20.66<br>LPIPS 0.28202 | 282.42 |
| Playroom | 29.9960<br>800.66 / 1082.27 | 30.1324<br>7.22 / 12.03 | **30.5245**<br>17.06 / 21.59 | 30.2892<br>17.10 / 21.63<br>10,205 步 | 30.5355<br>14.60 / 16.23<br>LPIPS 0.30767 | 30.5576<br>6.06 / 7.68<br>LPIPS 0.30796 | 168.31 |
| Church | 22.5059<br>1267.49 / 1568.80 | 20.7707<br>11.36 / 12.58 | 22.0680<br>58.62 / 76.15 | **23.9141**<br>58.53 / 76.06<br>19,921 步 | 22.7542<br>28.37 / 41.82<br>LPIPS 0.30751 | 22.7326<br>11.30 / 24.75<br>LPIPS 0.30821 | 558.73 |
| Truck | 25.4021<br>602.36 / 936.68 | 24.2142<br>7.67 / 9.11 | 24.9224<br>18.39 / 26.21 | **25.4580**<br>18.39 / 26.23<br>8,854 步 | 25.2845<br>12.56 / 13.93<br>LPIPS 0.18065 | 25.2578<br>7.62 / 8.99<br>LPIPS 0.18482 | 178.71 |
| DrJohnson | 29.0666<br>1018.03 / 1409.31 | 28.6831<br>7.47 / 8.92 | 29.3789<br>17.40 / 23.73 | **29.4100**<br>17.39 / 23.74<br>11,639 步 | 29.4430<br>13.33 / 15.66<br>LPIPS 0.31761 | 29.4437<br>5.45 / 7.78<br>LPIPS 0.31785 | 176.03 |
| Flowers | 21.5735<br>823.06 / 1275.69 | 21.1595<br>7.69 / 9.67 | **21.5066**<br>15.63 / 22.11 | 21.4781<br>15.58 / 22.07<br>7,459 步 | 21.4681<br>12.92 / 15.09<br>LPIPS 0.38364 | 21.4981<br>7.74 / 9.91<br>LPIPS 0.38665 | 152.79 |
| Treehill | 22.5899<br>847.41 / 1326.48 | 22.3672<br>6.82 / 8.90 | **22.7932**<br>12.42 / 14.40 | 22.5575<br>12.42 / 14.43<br>7,341 步 | 22.6392<br>11.56 / 12.89<br>LPIPS 0.42548 | 22.6107<br>6.16 / 7.49<br>LPIPS 0.42937 | 120.66 |
| Stump | 26.6376<br>882.56 / 1498.44 | 25.7965<br>6.57 / 8.65 | **26.2131**<br>11.73 / 18.46 | 26.2089<br>11.70 / 18.44<br>6,916 步 | 26.2823<br>11.09 / 12.21<br>LPIPS 0.27213 | 26.3062<br>6.19 / 7.32<br>LPIPS 0.27444 | 117.32 |
| Garden | 27.3336<br>1193.43 / 1973.34 | 26.2398<br>9.34 / 12.10 | 26.9825<br>16.78 / 21.56 | **27.4839**<br>16.83 / 21.61<br>6,167 步 | 27.3704<br>15.62 / 18.39<br>LPIPS 0.15049 | 27.3416<br>9.76 / 12.54<br>LPIPS 0.15645 | 115.30 |
| Bicycle | 25.2193<br>1132.38 / 1883.11 | 24.1890<br>8.54 / 13.04 | 24.7468<br>14.37 / 19.63 | **25.0560**<br>14.35 / 19.60<br>8,464 步 | 24.9787<br>11.14 / 12.84<br>LPIPS 0.29498 | 25.0058<br>6.25 / 7.95<br>LPIPS 0.29909 | 141.26 |
| **均值** | 26.7674<br>927.92 / 1301.60 | 25.8088<br>8.61 / 10.73 | 26.5454<br>23.78 / 29.90 | **27.1458**<br>23.75 / 29.88<br>9,697.9 步 | 26.8988<br>18.14 / 21.89<br>LPIPS 0.27585 | 26.8964<br>8.91 / 12.66<br>LPIPS 0.27805 | 221.08 |

**运行整套对照的成本。** 等时实验还要试跑、重复计时、对两组输出评分。两组一起实测平均 221.08 秒/景，15 景合计 3,316.23 秒（约 55 分 16 秒）。此数包含选择步数的成本，不能视为已知步数后单次微调的时间。

**场景差异。** Playroom、Flowers、Treehill 和 Stump 上，冻结 R69 的 PSNR 略高于等时 Adam。平均值只覆盖经典 15 景。相同计算时间下哪条路线更好，仍取决于场景。

共 3,313 张训练照片、481 张留出图。先按每景的测试图平均，再对 15 景等权平均。两组使用相同的 J6 文件和测试划分。等步组的单次合计含预读的评分图，等时组的单次合计含输入核验及回传，应在各组内比较。差值和速度比使用未取整记录计算。

[逐景 SSIM、LPIPS、数据集、视角数与高斯数](results/classic15.csv) · [每次试跑与评分选择](results/timing.csv) · [分组表格和计时范围](results/README.md)

## 稀疏更新怎样工作

1. **统一起点。** 有序 3DGS 输入先执行 [Stage 1 · J6](convertgs/j6/)，拟合方向权重、剪枝、补偿并做四轮解析校准。已有 WSR 模型可直接进入优化。R69 和 Adam 是从同一个 J6 出发的两条独立路线。
2. **每步只看一张训练图。** 第一轮按位置和朝向选择覆盖面大的相机，之后按种子打乱。稀疏组每次在原图的每个 2×2 网格选一个像素，同一台相机访问四次覆盖四种偏移。全像素组使用相同的相机顺序，处理整张照片。两组都按原相机投影。
3. **按 WSR 图像误差更新。** CUDA 同时考虑颜色加权和与归一化分母的变化。仅对本步有贡献的高斯推进 Adam 的动量与计数器。更新每点 75 个参数，包括位置、尺度、旋转、不透明度、颜色 SH 和方向 SH。整个微调过程点数不变，背景权重和深度上限固定。

[像素与相机顺序](convertgs/adam/sampling.py) · [WSR 前向和梯度](convertgs/adam/tiles9.cu) · [损失和参数更新](convertgs/adam/sparse42.cuh) · [等时搜索](convertgs/timing.py)

## 快速运行

### 1. 编译

推荐 Linux、Python 3.11、NVIDIA 显卡、CUDA Toolkit 12.8（含 nvcc）与兼容的 C++ 编译器。已在 RTX 5080、PyTorch 2.7.1 + cu128 环境验证。默认只需编译稀疏 Adam。切换显卡架构后请重新编译。

```bash
git clone https://github.com/Schordinger-Ronin/ConvertGS-Sparse-Adam.git
cd ConvertGS-Sparse-Adam
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
nvcc --version
python -m convertgs.adam.build
```

### 2. 准备场景

```text
data/my_scene/
├── stage1.ply          # 或 source.ply（有序 3DGS）
├── images/             # 已去畸变的训练照片
├── sparse/0/
│   ├── cameras.bin     # 或成对的 cameras.txt、images.txt
│   └── images.bin
└── split.json          # 可选，建议显式提供原始训练划分
```

- 相机与高斯要在同一坐标系。使用 COLMAP 的 PINHOLE 或 SIMPLE_PINHOLE、居中主点、黑背景，默认最大宽度 1,600 像素。可用 `--images images_4` 或 `--max-width` 指定实际图像目录与分辨率。
- 优先读取 `--split` 指向的文件，其次读取场景根目录的 `split.json`。例如 `{"train":["002.jpg","003.jpg"],"test":["001.jpg"]}`。只有 train 中的图像用于微调。没有划分文件时，注册图像按文件名排序，从第一张开始每八张留出一张。请与生成原模型时的测试集保持一致。
- 支持带几何、不透明度和 0 至 3 阶颜色 SH 的 Graphdeco PLY，以及带 16 维方向 SH 和全局参数的三阶 WSR PLY。普通 XYZ 或 RGB 点云缺少必要的高斯参数。输入和输出必须是不同路径，已存在的结果不会被覆盖。

### 3. 直接运行一次

已有 Stage 1 的模型时，下面的命令执行 3,584 步，输出一个 WSR 模型与同名计时文件。若已知要复用的步数，直接指定 `--steps` 即可省去预算搜索。

```bash
python main.py --input data/my_scene/stage1.ply --scene data/my_scene \
  --steps 3584 --output runs/sparse.ply
```

从原版 3DGS 输入时还需要 GLM 头文件和 J6 内核。Debian / Ubuntu 可安装 `libglm-dev`，也可将 `GLM_INCLUDE_DIR` 设为包含 `glm/glm.hpp` 的目录。以下命令在一个进程中先转换再优化，可去掉 `--save-j6` 节省一次写盘。预算只约束 J6，输入点数不足时不会补点。

```bash
python -m convertgs.j6.build
python main.py --input data/my_scene/source.ply --scene data/my_scene \
  --budget 1000000 --save-j6 runs/j6.ply --steps 3584 --output runs/converted.ply
```

### 4. 选择对照方式

**等步数。** 使用同一份 WSR、相机和训练照片，分别运行两个优化器。加上 `--repeat-three` 会先预热，再各运行三次，计时取中位数、导出第三次结果，沿用原等步实验的规则。

```bash
python -m convertgs.full.build
for method in full sparse; do
  python main.py --input data/my_scene/stage1.ply --scene data/my_scene \
    --method "$method" --steps 3584 --repeat-three --output "runs/${method}_3584.ply"
done
```

**等计算时间。** 有本景预算时可以直接传入秒数。以下 18.39 秒是历史 Truck 的示例，其他场景应使用各自的预算。

```bash
python main.py --input data/my_scene/stage1.ply --scene data/my_scene \
  --seconds 18.39 --output runs/budget.ply
```

也可以让程序在本机先实测冻结的 R69。以下可选命令使用配套仓库的固定版本和权重。仅指定自己信任的代码目录，程序会从那里导入 Python 模块并加载 CUDA 动态库。此模式需要上面的 J6 依赖。

```bash
git clone https://github.com/Schordinger-Ronin/ConvertGS-J6-R69.git ../ConvertGS-J6-R69
git -C ../ConvertGS-J6-R69 checkout 26f7aec8df6da3da208fab231330c2e52f34296d
python -m convertgs.j6.build
(cd ../ConvertGS-J6-R69 && python -m convertgs.r69.build)
python main.py --input data/my_scene/stage1.ply --scene data/my_scene \
  --match-r69 ../ConvertGS-J6-R69 --output runs/matched.ply
```

R69 预热后重复三次，取中位时间。Adam 用 96 和 640 步预估速度，最多尝试四种完整步数，每种独立重启三次。步数决定余弦学习率计划。程序只用耗时选择结果，不看测试画质。若最接近的时间偏差仍大于 1%，会明确标记 `matched=false` 并导出最接近的一次。**预算只约束选中的单次计算，整个命令会因试跑和重复测量耗时更长。**

## 如何读计时文件

例如 `runs/matched.ply` 对应 `runs/matched.timing.json`。CLI 负责生成模型和计时，不读取测试照片评分。画质由独立评分流程计算，补测 LPIPS 不计入微调时间。

| 字段 | 范围 |
|---|---|
| `compute_s` | 单次同步计算。含准备优化器、上传训练照片、更新和检查。等步复测取三次中位时间 |
| `steps`、`target_s`、`relative_error` | 最终步数、预算秒数及相对误差。后两项仅限等时模式 |
| `search_compute_s` | 两次短测和所有 Adam 候选的计算时间，包含选中的那次，不含预热和 R69 |
| `r69`、`attempts`、`group` | 依模式记录参考网络、各候选或固定步数的测量值，含显存峰值及传回 CPU 的时间 |
| `j6_s`、`j6_export_s`、`export_s` | 可选的 J6 转换、中间文件写出和最终 PLY 写出 |
| `total_wall_s` | 从进入运行函数到最终 PLY 写完的实际经过时间，包含导入、加载、可选转换、预热、试跑与所有重复。排除 Python 启动、参数解析、预先编译、写计时 JSON 和独立评分 |

同一随机种子可重现相机与采样偏移顺序。GPU 原子累加、负载和首次编译会影响末位数值与耗时。运行前需为训练图片预留显存，每张 RGB 图按每像素 6 字节预取，另需模型、优化器及工作缓冲区。

## 核验

```bash
# 仅用 Python 标准库复核 15 景的选择结果
python -m unittest tests.test_records tests.test_timing -v
# 安装依赖后运行所有 CPU 测试
python -m unittest discover -s tests -v
# 需要编译两种 Adam。使用临时合成数据，无需真实场景
python -m tests.gpu_smoke
# 另外检查有序 PLY 转换和实测 R69 的可选路径
python -m tests.gpu_smoke --j6 --r69 ../ConvertGS-J6-R69
```

J6 有序贡献渲染器改自 Graphdeco，保留[原许可及出处说明](convertgs/j6/alpha_score/README.md)，限非商业研究和评估。WSR 模型格式参照 [Sort-Free Gaussian Splatting](https://github.com/LiYukeee/sort-free-gs)。本项目提供 ConvertGS 对照实验的 CUDA 优化实现。
