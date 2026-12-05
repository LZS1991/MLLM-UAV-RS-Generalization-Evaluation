# 05_source_context_readout：三项补跑实验

对应 `修改方案-专家意见-20261117.md` 的第 1、3、5 项。三项都要跑模型或读特征，因此与
论文改稿分开：脚本在这里，结果写进 `05_source_context_readout_out/`，回填由下一轮改稿完成。

## 环境

```
torch torchvision transformers timm scikit-learn pillow numpy tqdm
```

`r00_common.py` 会优先读仓库的 `utils/config.py`，再按盘符探测。换机器时改环境变量即可，
不必动代码：

| 变量 | 含义 |
|---|---|
| `R17_DATA` | 含 `*_cropped_objects_224` 的数据根目录 |
| `R17_FEAT_DET` | 目标裁剪特征缓存 |
| `R17_FEAT_CLS` | 图像级特征缓存（自动优先 `*_repaired`） |
| `R17_COCO` | 原始 COCO 标注根目录（r02、r01 的序列键需要） |
| `R17_OUT` | 结果目录，默认 `<repo>/05_source_context_readout_out` |

先跑一次预检，确认五条路径都打印出来且不为 `<missing>`：

```bash
python r00_common.py    # 只打印 PATHS
```

## 三项任务

### r01 同源 / 同序列屏蔽检索

```bash
python r01_source_masked_retrieval.py --audit-only      # 30 秒，只做重叠审计
python r01_source_masked_retrieval.py --quick           # 15 个代表模型，每类 300 query
python r01_source_masked_retrieval.py --device cuda --resume   # 29 模型全量
```

**先说结论**：`--audit-only` 已经暴露一个必须回填论文的事实。裁剪文件名是
`<image_id>_<object>.jpg`，而这个 id 在**每个 split 内部从 0 重新编号**，所以文章 S13.6
报的“同源重叠 0.09–0.91”是跨 split 比 id 造成的假象。用 COCO 标注恢复原始文件名后：

| 数据集 | 旧口径（比 crop id） | 真同源（比文件名） | 同序列 / 同场景 |
|---|---:|---:|---:|
| VisDrone2019-DET | 0.790 | 0.000 | 0.048 |
| UAVDT | 0.906 | 0.000 | 1.000 |
| RSOD | 0.443 | 0.000 | 0.773 |
| NWPU-VHR-10 | 0.115 | 0.000 | 0.000 |
| DOTA-v2.0 | 0.620 | 不可得（只有 v1.5 标注） | 不可得 |
| TGRS-HRRSD | 0.087 | 不可得（标注为 VOC） | 不可得 |

真正的泄漏在序列/场景层，且 UAVDT 是满值。`--quick` / 全量跑出的 `R01_group_summary.csv`
给出三种条件下的组均值，用来回答“分数和排序有多少来自重叠”。

耗时：CPU 上 VisDrone 单格约 3–5 分钟（gallery 34 万、query 3.9 万）；有 GPU 时用
`--device cuda`。`--resume` 可断点续跑。

### r02 上下文 / 尺度对照

```bash
python r02_context_scale.py --dry-run --per-class 40    # 只裁剪，核对 target_share / target_px
python r02_context_scale.py --device cuda               # 8 模型 × 2 数据集 × 3 窗宽
```

窗宽 `w ∈ {1.0, 1.5, 2.0}` 围绕 bbox 中心扩大，再统一 resize 到 224。因此 `w` 同时改变
背景占比与目标分辨率，脚本把两列都记下来：

- `target_share` = bbox 面积 / 窗口面积
- `target_px` = √bbox 面积 / w，即目标在 224 输入上的等效像素

两个数据集的量级差正好构成对照：VisDrone 目标原始 33 px（w=2 时 16.5 px），
NWPU-VHR-10 为 94 px（w=2 时 47 px）。判读规则写在 `R02_context_report.md`：随 `w` 变化的
量若跟着 `target_px` 走而不是跟着 `target_share` 走，那就是尺度效应而非背景效应。

耗时：裁剪约 3 分钟/数据集/窗宽；提特征按每模型每数据集 5000–8000 张计。

### r02b 上下文与尺度（不需要原始大图）

原设计的 `r02_context_scale.py` 要扩大 bbox 窗口，必须有原始检测大图。只有裁剪图时用这一支：

```bash
python r02b_center_scale.py --dry-run                        # 只生成四种条件
python r02b_center_scale.py --per-class 60 --device cuda     # 约 55 分钟
python r02b_center_scale.py --per-class 100 --device cuda    # 约 1.5 小时
```

默认 13 个模型覆盖八个组（Sup(RS-MTP) 不纳入，那两个检查点的目标裁剪特征来自缺陷加载器）。
输出四张表：`R02b_cells.csv`（逐格）、`R02b_summary.csv`（按数据集×条件）、
`R02b_groups.csv`（按组×条件）、`R02b_ordering.csv`（组排序是否翻转）。

`R02b_ordering.csv` 是关键产出：它把每个条件下按 R3 排出的组序列与 `base` 比较，报相同/不同、
逆序对数、以及具体哪几对调换了位置。排序若四条件一致，说明组比较不依赖裁剪窗口；若不一致，
则凡报组排序的地方都得同时写明窗口。

它从同一张 224 裁剪图派生四个条件，把「目标占比」与「上下文内容」分开：

| 条件 | 做法 | 目标线性尺寸 | 边框内容 |
|---|---|---|---|
| `base` | 原样 | 1× | 真实背景 |
| `tight` | 中心 50% 放大回 224 | 2× | 更少真实背景 |
| `shrink` | 缩到 50% 再黑边补回 224 | 0.5× | 黑色 |
| `shrink_edge` | 缩到 50% 再按边缘复制补回 224 | 0.5× | 边缘外推 |

判读规则写在 `R02b_report.md`：`shrink_edge − shrink` 固定目标尺寸、只变边框内容，若该差很大，
说明指标跟着「边框里是什么」走，Discussion 的背景解释有支撑；若该差接近 0、变化集中在
`tight` 与 `shrink`，说明指标跟着目标占比与分辨率走。

**它做不到的**：无法把窗口扩大（裁剪图外没有像素），真正的 `w > 1` 实验仍需原始检测大图。
这一支能界定「已发表的几何量有多少可能是目标占比的产物」，这也是没有原图时能回答的部分。

### r03 读出与 token 结构审计

```bash
python r03_readout_audit.py --audit                 # 只查 token 结构，几分钟
python r03_readout_audit.py --per-class 200 --device cuda   # 加读数对照
python r03_readout_audit.py --repeat-check --device cuda    # 判定特征是否可复现
python r03_readout_audit.py --report-only           # 只重建报告，不碰模型
```

`--report-only` 从已有的两个 CSV 重建 `R03_report.md`，改完渲染逻辑不必重跑模型。
`--repeat-check` 对同一批图跑两遍前向，报每个模型两次特征的余弦相似度与是否逐位相同：
确定性读出应为 1.0 且 `identical=True`，依赖随机遮蔽的读出会低于 1。这是判断
「某模型的已发表特征能否复现」的唯一直接证据。

出版用的提取走**四条不同的前向路径**，去掉的 token 数量并不相同，脚本按路径重建：

| 路径 | 模型 | 取出规则 | 进入均值的 token 数 |
|---|---|---|---|
| `dinov3_extract_features` | DINOv3 ×3 | `[:, 1+4:, :]`，去 CLS **和** 4 个 register | 196 |
| `transformers_extract_features` | google-vit / BEiT / ViT-MAE | token 数非完全平方则去首 token | 196（patch16）或 256（patch14） |
| `timm_extract_features` | DeiT3 / EVA-02 | 同上 | 同上 |
| `RVSA_MTP.forward` | MTP ×2 | 无 CLS，全部 token | 196 |

`R03_token_structure.csv` 的 `published_rule` 与 `n_kept` 两列就是逐模型的核对结果。
已经可以预判并会在表里得到确认的有两点：

1. **MTP 没有 CLS token**。`RVSA_MTP` 的 `pos_embed` 长度为 `num_patches`，类里没有
   `cls_token`，`forward` 直接返回 patch 序列，所以 patch mean 不是选择而是唯一读出，
   「补一个 CLS 对照」对 MTP 不成立。
2. **DINOv3 的 register 确实被剔除**。专用函数 `dinov3_extract_features` 显式切片
   `[:, 5:, :]`，201 个 token 只留 196 个 patch。主文表 3 的
   「class token and 4 registers removed」与实现一致。

> **ViT-MAE 的读出与其余家族不同，这一条需要单独看。** 掩码自编码器的 encoder
> **只编码通过随机遮蔽的那些 patch**，这是 MAE 的原始设计，不是实现错误。224 px、patch 16、
> 遮蔽率 0.75 下，encoder 序列就是 1 个 CLS 加 49 个可见 patch，共 **50** 个 token，
> 而不是 197 个。出版用的提取对这个序列求均值，等于只对图像随机四分之一的 patch 取平均，
> 与其它 MIM 模型的「196 个 patch 全平均」不是一回事。
>
> 后果有两条。第一，每次前向的遮蔽不同，同一张图的特征会变，而缓存只提了一次，所以表里的
> MAE 数值是「某一次遮蔽」的结果，用 `--repeat-check` 可以判定它到底稳不稳。第二，即使遮蔽
> 固定，只覆盖四分之一的 patch 也会让几何与 k-NN 与同组其它模型不可直接比。
>
> 注意这不是 decoder：`ViTMAEForPreTraining.hidden_states[-1]` 是 encoder 的最后一层，
> 只是它的长度因为遮蔽而缩短了。脚本同时报 `n_tokens_encoder` 与 `n_tokens_published`，
> 若两者不同还会对两套读数各算一遍指标。

> **MTP 的权重需要显式加载。** `init_mtp_vit_model` 只跑 `_init_weights` 与 `fix_init_weight`，
> 从不调用 `init_weights()`，所以构造出来的网络是截断正态初始化，`pretrained` 路径里的 checkpoint
> 并未载入 —— 这正是 SM S7 记录的缺陷。脚本现在构造后补调 `init_weights()`，成功时结构表 `note`
> 写 `checkpoint loaded via init_weights(); metrics comparable`，失败则写明指标不可比。
> 不补调时 MTP 的 R3 会高到 0.77（随机网络的特征高度集中），与论文的 0.23 相差 2.7 倍；
> 补调后应回到 0.23 附近。结构结论（无 CLS、196 token）不受影响，那是架构属性。

前向输出按家族取不同字段，脚本不假设 `last_hidden_state` 一定存在：BEiT 加载为
`BeitForImageClassification`（`ImageClassifierOutput`）、MAE 加载为 `ViTMAEForPreTraining`
（`ViTMAEForPreTrainingOutput`），两者的 token 序列都在 `hidden_states[-1]`；four-dimensional
特征图（ConvNeXt 系）会先展平。三者任一缺失时脚本报出具体输出类型而不是静默跳过。

**读数指标只在同一次运行内部可比。** r03 用「每类固定抽样 + 70/30 随机划分」，与论文的
「全量 + 官方划分 + 五次重复」不是同一口径，所以 `R03_readout_cells.csv` 里的绝对值不能直接
对上主文表；能读的是同一模型内 `encoder` / `published` / `cls` / `no_reg` 之间的差。

`R03_readout_cells.csv` 给 `published` / `cls` / `no_reg` 三种读出的 R3、H_var、k-NN、NMI，
用来量化「组序条件于 patch-mean 读出」这句话的分量。`no_reg` 只有 DINOv3 会生成，用来单独
衡量 4 个 register 对均值的影响。

## 输出清单

| 文件 | 内容 |
|---|---|
| `R01_source_audit.csv` | 六数据集的三种重叠口径 |
| `R01_retrieval_conditions.csv` | 逐 模型×数据集×条件 的 R@k / mAP / 机会水平 |
| `R01_group_summary.csv` | 九组三条件均值与相对原协议的改变量 |
| `R01_report.md` | 可读摘要 |
| `R02_context_cells.csv` | 逐 模型×数据集×窗宽 的几何、距离比、k-NN |
| `R02_context_summary.csv` | 每窗宽均值与相对 w=1.0 的差 |
| `R02_context_report.md` | 可读摘要与判读规则 |
| `R03_token_structure.csv` | token 数、结构、CLS/register 数 |
| `R03_readout_cells.csv` | 三种读出的指标 |
| `R03_report.md` | 可读摘要 |

## 不要做的事

- 不要用 r01 的结果覆盖 `tables/S13.3_fisher_metrics.csv` 或 `S13.4_retrieval_evaluation.csv`。
  那两个是已发表协议下的归档值，新条件另存，回填时在 SM 新增小节。
- 不要对 GFM_SwinB、MTP_ViT_B_RVSA、MTP_ViT_L_RVSA 跑 r01 的目标级重算。三个检查点的
  目标裁剪特征是缺陷加载器产出的，脚本会主动拒绝并在报告里写明。
- r02 会临时写裁剪图到系统临时目录，默认跑完即删；要留档加 `--keep-crops`。


## 常见报错

### `ModuleNotFoundError: No module named 'util'`

已在 `r00_common.py` 修掉，不再需要手工处理。原因是 `models/torch_model.py` 在模块顶层
导入 `libraries/satmae_pp.py`，后者执行 `from util.pos_embed import ...`，而 `util/` 位于
`libraries/SelectiveMAE/`。`r00_common` 现在显式把 `libraries`、`libraries/SelectiveMAE`、
`libraries/MTP`、`models` 注入 `sys.path`，所以只要用本目录的脚本就不会再出现。
如果你看到这个错，说明用的是旧版 `r00_common.py`，重新拷一份即可。

### `COCO <missing>`

`r01` 判断同源/同序列需要 COCO 标注里的 `images` 数组（id 与 file_name），**不需要原始检测大图**。
两种补法：

**A. 直接指向原始标注目录**

```bash
python r01_source_masked_retrieval.py --audit-only --coco G:/01_DeepLearningData/01_ObjectDetection/UAV_Object_Detection_Data/OriginData_COCO_format
```

**B. 用精简索引（推荐，约 1 MB）**

在**有原始标注的机器**上导出：

```bash
python export_coco_index.py                # 写到 <out>/coco_index/
```

然后把 `05_source_context_readout_out/coco_index/` 整个目录拷到运行机器，放在下面任一位置，
`r00_common` 会**自动探测**，不必再传 `--coco`：

- `<仓库>/05_source_context_readout_out/coco_index/`
- `<仓库>/coco_index/`
- `<仓库>/05_source_context_readout/coco_index/`

也可以显式指定，两种写法等价：

```bash
python r01_source_masked_retrieval.py --audit-only --coco <路径>/coco_index
python run_all.py --stage quick --coco <路径>/coco_index
```

精简索引每个数据集每个 split 只保留 `{"images":[{id, file_name}]}`，`coco_image_map` 会自动识别
`instances_<split>_images.json` 这种文件名。

没有 COCO 时 `r01` 不会崩，但只能报 `cropid` 一列，也就是论文已撤回的那个口径，`file` 与
`series` 两列为 `n/a`，答案不完整。

### `r02` 报 `no COCO annotation` 或找不到图片

`r02` 需要**原始检测大图**（`OriginData_COCO_format/<dataset>/train_data/*.jpg`），
精简索引不够用，因为要把目标重新裁剪成不同窗宽。那台机器若没有原图，`r02` 只能在有原始数据的
机器上跑，或先把对应数据集的原图拷过去。
