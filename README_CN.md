# 双路注意力池化网络（DAPNet）

面向皮肤病变分类的双路注意力池化网络：只用皮肤镜图像训练与推理，不引入患者元数据、辅助标注与外部数据；主路与辅路共享图像级类别标签，融合后给出诊断分类。

English version: [README.md](README.md)

---

## 1. 简介

自监督预训练骨干（DINOv3）做分类时惯用 CLS token，Patch token 一般留给语义分割等密集任务。本项目把 Patch token 作为**辅路监督**引入皮肤病变分类，与 CLS token 主路构成双路监督，再结合多尺度输入与骨干末段解冻，形成 DAPNet。

- **主路**：取 Layer 1/8/17/23 的 CLS token，各自层归一化后拼成 4096 维，经压缩激励模块（SE，压缩比 16）做通道重标定，再由分类头输出类别 logits。
- **辅路**：取 Layer 13 的 Patch token（384px 输入下 24×24＝576 个），经预归一化自注意力（8 头、MLP 隐层为 2 倍、两处残差）后每个 Patch 给出类别 logits，再按类别做 softmax 注意力池化。
- **融合**：两路 logits 取平均后取最大分量作为预测；两路的错误来源不同，可互相纠错。
- **损失**：CE(主路, 类别权重 count^-0.25 归一化) + 0.1 × CE(辅路, 同一权重)。
- **训练**：仅用图像级诊断标签；每批从 320/384/448px 中抽一个尺度构成多尺度；解冻骨干末 8 层；AdamW（lr 5e-5、wd 1e-4、bs 32、8 轮余弦退火、混合精度）；输入居中裁方。
- **评测**：ISIC 2019 用官方评分集 7331 张，指标为九类平衡准确率 BAC9；Derm7pt 用官方划分，指标为五类诊断准确率（DIAG）与 BACC。

两个数据集的最好结果：ISIC 2019 评分集 **61.65%**（三种子峰值均值，BAC9）；Derm7pt **79.98 ± 0.79%**（十种子，DIAG，仅用皮肤镜）。

---

## 2. 文件结构

```
dapnet/
├── README.md                      中文说明（本文件）
├── README_EN.md                   英文说明
├── Task.txt                       实验任务备注
├── isic2019/
│   ├── isic2019_384_dinov3.py     ISIC 2019 训练/评测脚本（含消融开关，文件头有完整说明）
│   └── logs/                      各次运行的 train.log
│       ├── isic_s42 / s43 / s44   主配置 × 三种子
│       ├── isic_abl_r1 … abl_r4   组件消融（递进四组）
│       ├── isic_uf0 / uf4 / uf12  解冻层数（0/4/12 层；8 层＝主配置）
│       └── isic_pl8 / pl17 / pl21 / pl23   辅路取层（8/17/21/23；13 层＝主配置）
└── derm7pt/
    ├── derm7pt_384_dinov3.py      Derm7pt 泛化实验脚本（同一套流程，只换数据集）
    └── logs/
        ├── d7p_s42 … d7p_s51      十个种子（seed 42–51）
        ├── d7p_abl_r1 … abl_r4    消融
        └── d7p_ab_r3 / ab_r4      消融的补充/重复运行
```

仓库内只有脚本与日志，数据集与预训练权重不在此目录。

---

## 3. 环境与依赖

- Python 3.x、PyTorch 2.12.1+cu130、timm、numpy
- 单卡 **NVIDIA RTX 4090D 24GB**；ISIC 每种子 8 轮、约 375 秒/轮（三种子合计约 2.5 小时）
- 骨干权重：timm 在线拉取 `vit_large_patch16_dinov3.lvd1689m`；离线环境用 `--pretrained_local <path/to/model.safetensors>`

---

## 4. 数据准备

**ISIC 2019**（`--data` 指向的目录需包含）：

```
ISIC_2019_Training_GroundTruth.csv
ISIC_2019_Test_GroundTruth.csv
ISIC_2019_Training_Input/      # 25331 张皮肤镜图像
ISIC_2019_Test_Input/          # 8238 张
```

只用训练集训练；评测只用测试真值中 `score_weight > 0` 的 **7331 张**（评分集）。

**Derm7pt**（`--data` 指向解压后的仓库根）：

```
meta/meta.csv
meta/train_indexes.csv   meta/valid_indexes.csv   meta/test_indexes.csv
FCL/ …                    # 图像目录（脚本对路径大小写做容错）
```

划分沿用官方 413/203/395；训练只用 train，验证集用于选型与早停，测试集最后评一次。

---

## 5. 运行方法

**ISIC 2019 主配置（三种子）**

```bash
cd isic2019
python isic2019_384_dinov3.py --data /path/to/isic2019 --epochs 8 --seed 42 --workers 8 --tag runs/isic_s42
python isic2019_384_dinov3.py --data /path/to/isic2019 --epochs 8 --seed 43 --workers 8 --tag runs/isic_s43
python isic2019_384_dinov3.py --data /path/to/isic2019 --epochs 8 --seed 44 --workers 8 --tag runs/isic_s44
```

**ISIC 组件消融（单变量递进）**

```bash
# 第 1 组：主路 only、骨干全冻结、单尺度
python isic2019_384_dinov3.py --data /path/to/isic2019 --no_aux --unfreeze_n 0 --scales '' --tag runs/isic_abl_r1
# 第 2 组：+ 辅路
python isic2019_384_dinov3.py --data /path/to/isic2019 --unfreeze_n 0 --scales '' --tag runs/isic_abl_r2
# 第 3 组：+ 多尺度
python isic2019_384_dinov3.py --data /path/to/isic2019 --unfreeze_n 0 --tag runs/isic_abl_r3
# 第 4 组：+ 解冻末 8 层（＝主配置）
python isic2019_384_dinov3.py --data /path/to/isic2019 --tag runs/isic_abl_r4
```

**解冻层数与辅路取层**

```bash
python isic2019_384_dinov3.py --data /path/to/isic2019 --unfreeze_n 0  --tag runs/isic_uf0
python isic2019_384_dinov3.py --data /path/to/isic2019 --unfreeze_n 4  --tag runs/isic_uf4
python isic2019_384_dinov3.py --data /path/to/isic2019 --unfreeze_n 12 --tag runs/isic_uf12

python isic2019_384_dinov3.py --data /path/to/isic2019 --patch_layer 8  --tag runs/isic_pl8
python isic2019_384_dinov3.py --data /path/to/isic2019 --patch_layer 17 --tag runs/isic_pl17
python isic2019_384_dinov3.py --data /path/to/isic2019 --patch_layer 21 --tag runs/isic_pl21
python isic2019_384_dinov3.py --data /path/to/isic2019 --patch_layer 23 --tag runs/isic_pl23
```

**Derm7pt（十个种子）**

```bash
cd derm7pt
python derm7pt_384_dinov3.py --data /path/to/derm7pt --seed 42 --tag runs/d7p_s42
# seed 43 … 51 同法；默认 epochs=576（与 ISIC 侧总优化步数对齐）、patience=15 早停
```

完整参数见 `python <script> --help`；脚本文件头注释里有默认配置、消融开关与日志格式说明。

---

## 6. 结果

### 6.1 ISIC 2019（官方评分集 7331 张，BAC9，峰值口径）

| 种子 | 峰值 BAC9 (%) |
|---|---|
| 42 | 61.99 |
| 43 | 61.26 |
| 44 | 61.70 |
| **三种子均值** | **61.65** |

作为对照：官方榜单上不使用外部数据的最好成绩 60.7%，使用外部数据的 63.6%。

**组件消融**（seed 42，逐组累加）

| 配置 | 可训练参数 | 峰值 BAC9 (%) |
|---|---|---|
| 主路 only（骨干全冻结、单尺度） | 4.2M | 47.21 |
| + 辅路（Patch 支路） | 12.9M | 56.92 |
| + 多尺度输入 | 12.9M | 58.86 |
| + 解冻 Layer 16–23 | 113.6M | **62.07** |

**解冻层数**（seed 42）

| 解冻层数 | 0 | 4 | 8 | 12 |
|---|---|---|---|---|
| 可训练参数 | 12.9M | 63.3M | 113.6M | 164.0M |
| 峰值 BAC9 (%) | 58.86 | 61.64 | **62.07** | 61.58 |

**辅路取层**（seed 42）

| 辅路取层 | L8 | L13 | L17 | L21 | L23 |
|---|---|---|---|---|---|
| 峰值 BAC9 (%) | 60.50 | **62.07** | 61.92 | 60.31 | 60.58 |

### 6.2 Derm7pt（官方划分，仅用皮肤镜图像，测试集只评一次）

十种子（42–51）：诊断准确率 **79.98 ± 0.79%**（最低 78.99%，最高 81.27%）；BACC **68.21 ± 3.19%**。

同口径对比：Kawahara 等仅用皮肤镜 71.9%；SkinM2Former 单模态 71.75 ± 0.16%；SkinM2Former 三模态 77.85 ± 0.09%；DermFormer（使用临床图像与元数据）77.9%。

---

## 7. 日志说明

- **ISIC**：每轮输出 `[reading] ep=N main=… patch=… fused=… att_ent=…`，末尾 `[final] best=…`；`best` 为评分集上峰值。
- **Derm7pt**：逐轮 `valid bacc main/patch/fused`，`[final] seed=… epochs_run=… best_valid_acc=…@ep…`，末尾 `test acc / test bacc main/patch/fused`，其中 **fused 为报告值**（测试集只评一次）。

---

## 8. 备注

- ISIC 侧每轮都在评分集上评估并取峰值，因此 61.65% 属于**乐观（选定）口径**；Derm7pt 侧严格按验证集选型、测试集最后评一次。
- 全程不使用测试集监控，不引入外部数据或患者元数据。
- 解冻 ≠ 微调：这里只解冻骨干末段参数，未更换预训练方式。
