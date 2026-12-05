#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""common.py：01_extraction_audit 的共享底座

原先 A / C / D / F / G0 / G2 / G 七个脚本各带一份 `load_model` 拷贝，
于是**同一个 GFM 加载缺陷在七处同时存在**（详见 A_audit_loaders.py）。
这里收敛成唯一一份，并采用修正后的版本。

对外提供
--------
    preflight()                    路径存在性（静默，缺失才报）
    list_images(root)              图像枚举，严格复刻主抽取脚本的口径
    load(key)                      加载模型，返回 Loaded
    tokens(loaded, px)             取 token 序列 (B,N,C) 或池化向量 (B,C)
    pooled(loaded, px)             取全局特征 (B,D)，GFM 会自动过投影头
    extract(loaded, paths, ...)    批量抽特征并 L2 归一化
    pca_metrics(X)                 (R1, R3, H_var)，与主稿同口径
    knn_top1(X, y)                 (mean, std)，k=5 / cosine / 5×3:7 / seed42
    determinism(loaded, paths)     两次前向的最大绝对差（查随机遮挡/随机丢弃）
    write_csv(rows, path, key)     写出并从旧文件合并去重（修掉旧的续跑 bug）
    read_done(path, key)           读已有结果，返回可跳过的键集合

三处加载缺陷的修正（依据见 A_audit_loaders.py 的审计输出）
----------------------------------------------------------
1. GFM_SwinB：ckpt 是 Swin-Base（128 宽 / [2,2,18,2] / 窗口 6 / 输入 192 /
   带 `encoder.` 前缀），原代码按 Swin-Tiny 构建，`strict=False` 下
   **真正赋值 0 个参数**。这里改走 GFM 官方 `swin_transformer.py`。
2. MTP_ViT_B/L_RVSA：ckpt 完整，但 `drop_path_rate=0.3` 且未 `.eval()`。
   这里加载后立即 eval。
3. facebook-vit-mae：HF ViTMAE 前向无条件随机遮挡，eval 也关不掉。
   这里提供 `determinism()` 供检测，抽取侧用多次平均降噪。
"""
import hashlib
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(REPO)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if REPO not in sys.path:
    sys.path.insert(0, REPO)
# models/torch_model.py 顶层 import libraries.satmae_pp，后者裸导入 util.pos_embed
for _sub in ("libraries/SelectiveMAE", "models", "libraries/RSP"):
    _p = os.path.join(PROJECT_ROOT, _sub)
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)

from utils.config import Config                                    # noqa: E402

config = Config()
DEVICE = "cpu"

# GFM 官方代码目录（swin_transformer.py 在那里）。只在抽 GFM 时需要，
# 与其他权重同根，跟着 config.TORCH_WEIGHTS_PATH 走。
GFM_CODE = os.path.join(config.TORCH_WEIGHTS_PATH, "GFM", "GFM-main")

# 主抽取脚本的扩展名白名单：只有这四种，不含 .tiff / .bmp
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif")

# 超大遥感图会触发 PIL 的 DecompressionBombWarning（>8900 万像素），
# 超过两倍上限则直接抛异常中断抽取。这里抬到 5 亿像素，只保留警告。
try:
    from PIL import Image as _PILImage
    if _PILImage.MAX_IMAGE_PIXELS is not None and _PILImage.MAX_IMAGE_PIXELS < 5e8:
        _PILImage.MAX_IMAGE_PIXELS = 5 * 10 ** 8
except Exception:                                                  # noqa: BLE001
    pass

# 各通道的输入边长。GFM 官方 config 是 192（窗口 6 需整除 48/4=12），
# 其余统一 224。
IN_SIZE = {"gfm": 192}


# ---------------------------------------------------------------------------
# 0. 体检
# ---------------------------------------------------------------------------
def preflight(verbose=False):
    """路径存在性检查。路径全部由 utils/config.py 按 os.name 决定，
    正常情况下什么都不打印；只有真正缺失时才报出来（否则会和上一轮一样，
    六个数据集被静默 skip、一帧特征都没写出去）。"""
    checks = [
        ("DATASET_DIR", config.DATASET_DIR),
        ("TORCH_WEIGHTS_PATH", config.TORCH_WEIGHTS_PATH),
        ("CUSTOM_CACHE_DIR", config.CUSTOM_CACHE_DIR),
        ("特征缓存目录", config.vfm_feature_cache_dir_cls),
    ]
    bad = [(n, p) for n, p in checks if not os.path.isdir(p)]
    if verbose:
        for n, p in checks:
            print(f"  {'OK  ' if os.path.isdir(p) else 'MISS'}  {n:18s} {p}")
    if bad:
        print("\n[FATAL] 以下路径不存在：")
        for n, p in bad:
            print(f"    {n:18s} {p}")
        print(f"        当前 os.name = {os.name!r}，"
              f"请改 utils/config.py 里 `if os.name == {os.name!r}:` 分支的那 5 行。")
        return False
    return True


def setup_torch():
    global DEVICE
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    return torch


# ---------------------------------------------------------------------------
# 1. 数据
# ---------------------------------------------------------------------------
def list_images(dataset_root, max_n=None):
    """严格复刻 `00_Step1_VFM_classification_extraction_features.py`
    的 `load_image_paths_and_labels()`：

        类别名 sorted；**类内用 os.listdir 原始顺序，不排序**；
        扩展名白名单 (.jpg .jpeg .png .tif)

    类内一旦写成 sorted，重抽特征就会与归档行错位，逐图余弦掉到 0.03 的假象
    （2026-11-10 踩过一次）。
    """
    classes = sorted([d for d in os.listdir(dataset_root)
                      if os.path.isdir(os.path.join(dataset_root, d))])
    paths, labels = [], []
    for ci, c in enumerate(classes):
        d = os.path.join(dataset_root, c)
        files = [f for f in os.listdir(d) if f.lower().endswith(IMG_EXT)]
        for f in files:
            paths.append(os.path.join(d, f))
            labels.append(ci)
    if max_n:
        paths, labels = paths[:max_n], labels[:max_n]
    return paths, np.array(labels), classes


def labels_only(dataset_name, max_n=None):
    """只取标签（用于读归档 .npy 后配标签），顺序与 list_images 一致。"""
    root = os.path.join(config.DATASET_DIR, dataset_name)
    _, y, cls = list_images(root, max_n)
    return y, cls


# ---------------------------------------------------------------------------
# 2. 模型
# ---------------------------------------------------------------------------
class Loaded:
    """加载结果。字段含义见模块 docstring。"""

    __slots__ = ("key", "model", "kind", "in_size", "n_prefix",
                 "has_cls", "processor", "head", "note")

    def __init__(self, key, model, kind, in_size=224, n_prefix=0,
                 has_cls=False, processor=None, head=None, note=""):
        self.key = key
        self.model = model
        self.kind = kind
        self.in_size = in_size
        self.n_prefix = n_prefix
        self.has_cls = has_cls
        self.processor = processor
        self.head = head
        self.note = note

    def __repr__(self):
        return (f"<Loaded {self.key} kind={self.kind} in={self.in_size} "
                f"prefix={self.n_prefix} cls={self.has_cls} "
                f"proc={'y' if self.processor else 'n'} "
                f"head={'y' if self.head else 'n'}>")


class GFMTokenHead:
    """GFM stage0 是 128 维，归档是 768 维。

    768 = 6 × 128，无法由任何单层直接得出（Swin-B 四层是 128/256/512/1024）。
    这里用一个**固定种子的正交** 128→768 线性映射做维度对齐：
    正交变换不改变余弦相似度、k-NN 结果与 PCA 谱，也不引入可训练参数，
    只让 GFM 与其余 768 维模型能同表比较。
    """

    def __init__(self, device=None):
        import torch
        import torch.nn as nn
        device = device or DEVICE
        self.proj = nn.Linear(128, 768, bias=False).to(device).eval()
        g = torch.Generator().manual_seed(20261110)
        q, _ = torch.linalg.qr(torch.randn(768, 128, generator=g))   # (768,128)
        with torch.no_grad():
            self.proj.weight.copy_(q.contiguous().to(device))

    def __call__(self, feats):
        return self.proj(feats)


def _load_gfm(name, key):
    """按 GFM 官方 config 构建 Swin-Base 并加载权重（主干 0 缺失）。"""
    import torch
    sw_file = os.path.join(GFM_CODE, "models", "swin_transformer.py")
    if not os.path.exists(sw_file):
        raise FileNotFoundError(
            f"找不到 GFM 官方代码：{sw_file}\n"
            f"        请把 GFM-main 整个目录放到权重目录下：\n"
            f"        {{TORCH_WEIGHTS_PATH}}/GFM/GFM-main/（其下应有 models/swin_transformer.py）")
    if GFM_CODE not in sys.path:
        sys.path.insert(0, os.path.join(GFM_CODE, "models"))
    if "swin_transformer" in sys.modules:
        del sys.modules["swin_transformer"]
    import swin_transformer as sw

    model = sw.SwinTransformer(
        img_size=192, patch_size=4, in_chans=3, num_classes=51,
        embed_dim=128, depths=[2, 2, 18, 2], num_heads=[4, 8, 16, 32],
        window_size=6, mlp_ratio=4., qkv_bias=True, qk_scale=None,
        drop_rate=0.0, drop_path_rate=0.1, ape=False, patch_norm=True,
        use_checkpoint=False)

    ck = os.path.join(config.TORCH_WEIGHTS_PATH, name)
    sd_raw = torch.load(ck, map_location="cpu", weights_only=False)["model"]
    sd = {k[len("encoder."):]: v for k, v in sd_raw.items()
          if k.startswith("encoder.")}
    msg = model.load_state_dict(sd, strict=False)
    core_missing = [k for k in msg.missing_keys if not k.startswith("head.")]
    if core_missing:
        raise RuntimeError(f"GFM 主干权重仍缺失 {len(core_missing)} 项："
                           f"{core_missing[:5]}")
    return Loaded(key, model.to(DEVICE).eval(), "gfm", in_size=192,
                  n_prefix=0, has_cls=False, head=GFMTokenHead(),
                  note="Swin-B(128/[2,2,18,2]/win6/in192)，stage0 128 维正交投到 768")


def _try_processor(weight_path):
    try:
        from transformers import AutoImageProcessor
        return AutoImageProcessor.from_pretrained(weight_path)
    except Exception:                                              # noqa: BLE001
        return None


def load(model_key, want_processor=False):
    """加载模型。返回 Loaded。所有从零构造的模型一律 `.eval()`。"""
    cfg = config.VFM_MODELS[model_key]
    name = cfg["model_name"]
    key = model_key.lower()
    proc = None

    if "gfm" in key:
        return _load_gfm(name, model_key)

    if "dinov3" in key:
        from models.huggingface_model import init_huggingface_model
        m = init_huggingface_model(config.CUSTOM_CACHE_DIR, name, DEVICE)
        if want_processor:
            proc = _try_processor(os.path.join(config.CUSTOM_CACHE_DIR, name))
        # 前缀 = CLS + 4 registers
        return Loaded(model_key, m.to(DEVICE).eval(), "dinov3", 224,
                      n_prefix=5, has_cls=True, processor=proc)

    if "selectivemae" in key:
        from models.torch_model import SelectiveMAEViT
        mt = name.split("/")[-1].replace(".pth", "")
        wp = os.path.join(config.TORCH_WEIGHTS_PATH, name)
        m = SelectiveMAEViT(model_type=mt, weight_path=wp,
                            image_size=config.IMAGE_SIZE).to(DEVICE)
        return Loaded(model_key, m.eval(), "selmae", 224, n_prefix=1, has_cls=True)

    if "mtp_vit" in key:
        from models.torch_model import init_mtp_vit_model
        m, _ = init_mtp_vit_model(config.TORCH_WEIGHTS_PATH, name, DEVICE)
        m = m.to(DEVICE)
        # ★★ 关键：RVSA_MTP.__init__ 只做了随机初始化 + self.pretrained = pretrained，
        #    从不调用自身的 init_weights()，所以 ckpt 里的权重一个都没进模型
        #    （实测只有 8/245 个参数逐值相同，其余 237 个是随机数，每次构造都变）。
        #    必须显式补一次 init_weights()，它内部才做 load_state_dict。
        m.init_weights()
        n_tr = sum(1 for mod in m.modules() if mod.training)
        m.eval()   # ★ drop_path_rate=0.3，不 eval 会逐 block 随机丢残差
        return Loaded(model_key, m, "mtp", 224, n_prefix=1, has_cls=True,
                      note=f"补调 init_weights() 后加载 ckpt；"
                           f"原 {n_tr} 个子模块为 train 态，已 eval()")

    if "satmaepp" in key:
        from models.torch_model import init_satmae_pp_model
        m, _ = init_satmae_pp_model(config.TORCH_WEIGHTS_PATH, name, DEVICE)
        return Loaded(model_key, m.to(DEVICE).eval(), "rsp", 224,
                      n_prefix=1, has_cls=True)

    if "sentinel2_swin" in key or "aerial_swin" in key:
        from models.torch_model import init_satlas_sentinel2_model
        m, _ = init_satlas_sentinel2_model(config.TORCH_WEIGHTS_PATH, name,
                                          config.IMAGE_SIZE, device=DEVICE)
        return Loaded(model_key, m.to(DEVICE).eval(), "satlas", 224,
                      n_prefix=0, has_cls=False)

    if ("rsp" in key) or ("resnet" in key):
        from libraries.RSP.rsp_model import init_rsp_model
        m = init_rsp_model(config.TORCH_WEIGHTS_PATH, name,
                          config.IMAGE_SIZE, DEVICE)
        # RSP 家族里 Swin 是纯 patch 网格、ResNet 已是池化向量，交给 tokens() 判
        return Loaded(model_key, m.eval(), "rsp", 224, n_prefix=0, has_cls=False)

    # 其余走 HF：ConvNeXt / BEiT / ViT / ViT-MAE / Swin-v2
    from models.torch_model import init_transformers_model
    m, _ = init_transformers_model(config.CUSTOM_CACHE_DIR, name,
                                   config.IMAGE_SIZE, DEVICE)
    if want_processor:
        proc = _try_processor(os.path.join(config.CUSTOM_CACHE_DIR, name))
    is_cnn = "convnext" in key
    note = ""
    if "vit-mae" in key or "vit_mae" in key:
        note = "ViTMAE 前向无条件随机遮挡，eval 不关闭；建议 --mae-repeats>1"
    return Loaded(model_key, m.to(DEVICE).eval(), "convnext" if is_cnn else "transformers",
                  224, n_prefix=1, has_cls=not is_cnn, processor=proc, note=note)


# ---------------------------------------------------------------------------
# 3. 前向
# ---------------------------------------------------------------------------
def build_transform(in_size=224, mean=None, std=None, bicubic=False):
    from torchvision import transforms
    interp = (transforms.InterpolationMode.BICUBIC if bicubic
              else transforms.InterpolationMode.BILINEAR)
    return transforms.Compose([
        transforms.Resize((in_size, in_size), interpolation=interp),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean or config.IMAGE_MEAN,
                             std=std or config.IMAGE_STD)])


def tokens(L, px):
    """取 token 序列或池化向量。

    返回 (tensor, ndim)：ndim=3 表示 (B,N,C)，2 表示 (B,C)，4 表示 (B,C,H,W)。
    """
    import torch
    with torch.no_grad():
        if L.kind == "gfm":
            # GFM 的 BasicLayer.forward 末尾带 PatchMerging，要 stage0 的
            # 128 维必须逐 block 迭代，不能调 layer(x)。
            x = L.model.patch_embed(px)
            if L.model.ape:
                x = x + L.model.absolute_pos_embed
            x = L.model.pos_drop(x)
            for blk in L.model.layers[0].blocks:
                x = blk(x)
            return x, 3
        if L.kind == "dinov3":
            out = L.model(pixel_values=px, output_hidden_states=True)
            return out.last_hidden_state, 3
        if L.kind in ("transformers", "convnext"):
            # ConvNeXt 走同一条路：它没有 forward_features，
            # 必须用 HF 的 output_hidden_states，末层是 (B,C,H,W)。
            out = L.model(pixel_values=px, output_hidden_states=True)
            if getattr(out, "last_hidden_state", None) is not None:
                return out.last_hidden_state, 3
            h = out.hidden_states[-1]
            return h, (3 if h.dim() == 3 else 4)
        if L.kind == "satlas":
            f = L.model.features(px)
            return f, f.dim()
        if L.kind == "selmae":
            from utils.feature_extraction import selectiveMAE_extract_features
            f = selectiveMAE_extract_features(L.model, px)
            if isinstance(f, tuple):
                f = f[0]
            return f, (3 if f.dim() == 3 else 2)
        # rsp / mtp
        f = L.model.forward_features(px)
        if isinstance(f, (list, tuple)):
            f = f[-1]
        return f, (3 if f.dim() == 3 else (4 if f.dim() == 4 else 2))


def from_tokens(L, t, ndim, readout="pooled"):
    """把一个 token/池化张量按 readout 归约为 (B,D)。"""
    if readout == "pooled" or ndim == 2:
        if ndim == 4:
            b, c = t.size(0), t.size(1)
            return t.permute(0, 2, 3, 1).reshape(b, -1, c).mean(dim=1)
        if ndim == 3:
            out = t.mean(dim=1)
        else:
            out = t
        return L.head(out) if L.head is not None else out
    if ndim != 3:
        raise ValueError(f"{L.key}: 输出是 {ndim} 维，没有 token 序列，无法比较读出")
    if readout == "all_mean":
        out = t.mean(dim=1)
    elif readout == "patch_mean":
        out = t[:, L.n_prefix:, :].mean(dim=1) if t.size(1) > L.n_prefix else t.mean(dim=1)
    elif readout == "cls":
        if not L.has_cls:
            raise ValueError(f"{L.key}: 该模型 token 序列无 CLS")
        out = t[:, 0, :]
    else:
        raise ValueError(readout)
    return L.head(out) if L.head is not None else out


def extract(L, paths, batch_size=16, variant="ours", readout="pooled",
            mae_repeats=1):
    """批量抽特征，返回 (N,D) 且已按行 L2 归一化。"""
    import torch
    from PIL import Image
    tf = None
    if variant != "official":
        if variant == "unit":
            mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
        else:
            mean, std = config.IMAGE_MEAN, config.IMAGE_STD
        tf = build_transform(L.in_size, mean, std, bicubic=(variant == "bicubic"))
    chunks = []
    for s in range(0, len(paths), batch_size):
        batch = paths[s:s + batch_size]
        if variant == "official":
            if L.processor is None:
                raise RuntimeError(f"{L.key}: 无 processor，official 变体不适用")
            imgs = [Image.open(p).convert("RGB") for p in batch]
            px = L.processor(images=imgs, return_tensors="pt")["pixel_values"].to(DEVICE)
        else:
            px = torch.stack([tf(Image.open(p).convert("RGB"))
                              for p in batch]).to(DEVICE)
        acc = None
        for _ in range(mae_repeats):
            t, nd = tokens(L, px)
            f = from_tokens(L, t, nd, readout).float()
            acc = f if acc is None else acc + f
        chunks.append((acc / mae_repeats).detach().cpu().numpy())
    X = np.concatenate(chunks, 0).astype(np.float32)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def determinism(L, paths, batch_size=8):
    """同一批图连做两次前向，返回最大绝对差。>1e-6 说明前向带随机性。"""
    import torch
    from PIL import Image
    tf = build_transform(L.in_size)
    sel = paths[:min(len(paths), batch_size)]
    px = torch.stack([tf(Image.open(p).convert("RGB")) for p in sel]).to(DEVICE)
    a = from_tokens(L, *tokens(L, px), readout="pooled").float()
    b = from_tokens(L, *tokens(L, px), readout="pooled").float()
    return float((a - b).abs().max())


# ---------------------------------------------------------------------------
# 4. 指标（与主稿同口径）
# ---------------------------------------------------------------------------
def pca_metrics(X):
    """Z = StandardScaler(X); v = PCA().explained_variance_ratio_
    R1 = v[0]; R3 = v[:3].sum(); H_var = -Σ v·ln(v)  （v=0 项按 0 计）"""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    X = X.reshape(X.shape[0], -1) if X.ndim > 2 else X
    Z = StandardScaler().fit_transform(X.astype(np.float64))
    v = PCA().fit(Z).explained_variance_ratio_
    v = v[v > 0]
    return float(v[0]), float(v[:3].sum()), float(-(v * np.log(v)).sum())


def knn_top1(X, y, k=5, n_splits=5, test_size=0.3, seed=42):
    from sklearn.model_selection import StratifiedShuffleSplit
    from sklearn.neighbors import KNeighborsClassifier
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size,
                                 random_state=seed)
    scores = []
    for tr, te in sss.split(X, y):
        clf = KNeighborsClassifier(n_neighbors=k, metric="cosine",
                                   n_jobs=-1).fit(X[tr], y[tr])
        scores.append(clf.score(X[te], y[te]))
    return float(np.mean(scores)), float(np.std(scores))


def mean_pairwise_cos(X, max_rows=3000, seed=0):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = (rng.choice(n, size=max_rows, replace=False) if n > max_rows
           else np.arange(n))
    S = X[idx] @ X[idx].T
    m = S.shape[0]
    return float((S.sum() - np.trace(S)) / (m * (m - 1)))


def sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:12]


# ---------------------------------------------------------------------------
# 4b. 权重是否真的进了模型（按值，不按键名）
# ---------------------------------------------------------------------------
def verify_weights(L, ckpt_path, key_prefix="model", data_key=None):
    """把模型的参数与 ckpt 逐值比对。

    为什么需要这个
    --------------
    `load_state_dict(..., strict=False)` 对「键名齐全但从不被调用」这种情况
    毫无察觉。实测：
        GFM_SwinB  原路径   键名命中 188/190，**逐值相同 0/190**
        MTP_ViT_B  原路径   键名命中 245/245，**逐值相同 8/245**
    两次构造之间 113/245 个参数不同（随机初始化），跨进程特征 max|Δ|=2.03。
    所以「键名对上了」根本不等于「权重载入了」。

    返回 dict：n_total / n_equal / ratio / n_interp / worst
    `n_interp` 是「形状不符、由加载器显式插值适配」的项数
    （如 MTP-L 的 pos_embed 784→196、rel_pos 55→27），属预期，不是缺陷。
    """
    import torch
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        for cand in (data_key, key_prefix, "state_dict", "model"):
            if cand and cand in raw and isinstance(raw[cand], dict):
                raw = raw[cand]
                break
    sd = raw
    if any(k.startswith("encoder.") for k in sd):
        sd = {k[len("encoder."):]: v for k, v in sd.items()
              if k.startswith("encoder.")}

    own = L.model.state_dict()
    total = len(own)
    eq, interp, worst = 0, 0, []
    for k, v in own.items():
        if k not in sd:
            continue
        if sd[k].shape != v.shape:
            interp += 1
            continue
        if torch.equal(v.detach().cpu(), sd[k]):
            eq += 1
        else:
            worst.append((k, float((v.detach().cpu() - sd[k]).abs().max())))
    worst.sort(key=lambda x: -x[1])
    comparable = total - interp
    return dict(n_total=total, n_equal=eq, n_interp=interp,
                ratio=eq / comparable if comparable else 0.0,
                worst=worst[:3])


# ---------------------------------------------------------------------------
# 5. CSV 读写：修掉旧的续跑 bug
# ---------------------------------------------------------------------------
def read_done(path, key_cols):
    """读已有结果里**有效**的键。

    旧脚本写的是：
        done = {r[..] for r in rows if isinstance(r.get("note",""), str) and not r.get("note")}
    但 pandas 读到空 note 是 NaN（不是 str），条件恒 False，
于是 `done` 永远为空、每次重跑都全量重算并追加，C 的输出因此
    52 行里只有 26 个唯一键，且 6 个键存在两个版本互相冲突。
    """
    if not os.path.exists(path):
        return set(), []
    try:
        prev = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as e:                                         # noqa: BLE001
        print(f"（读取 {path} 失败，视为空：{e}）")
        return set(), []
    for c in key_cols:
        if c not in prev.columns:
            print(f"（{path} 缺列 {c}，视为空）")
            return set(), []
    note_ok = (prev["note"].isna() if "note" in prev.columns
               else pd.Series(True, index=prev.index))
    good = prev[note_ok]
    done = set(map(tuple, good[key_cols].astype(str).values))
    print(f"续跑：{path} 已有 {len(prev)} 行，其中 {len(good)} 条有效（"
          f"{len(done)} 个唯一键）将跳过")
    return done, prev.to_dict("records")


def write_csv(rows, path, key_cols):
    """写出前按键去重，后写入者覆盖先写入者。"""
    if not rows:
        print("[WARN] 没有结果可写")
        return
    df = pd.DataFrame(rows)
    for c in key_cols:
        if c not in df.columns:
            df[c] = ""
    before = len(df)
    df["_ord"] = range(len(df))
    df = (df.sort_values("_ord")
            .drop_duplicates(subset=key_cols, keep="last")
            .drop(columns="_ord"))
    if before != len(df):
        print(f"（去重：{before} → {len(df)} 行）")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"写出 {path}（{len(df)} 行）")
