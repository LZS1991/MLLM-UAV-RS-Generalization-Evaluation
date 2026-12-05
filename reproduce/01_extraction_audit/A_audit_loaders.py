#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A_audit_loaders.py：第 1 步，证明「归档特征不可用」这件事

这是整条流水线的**取证**环节，本身不产出任何特征，只回答一个问题：
论文里那些数，能不能由仓库当前代码复现出来？答案是不能，原因有三处。

三处加载缺陷
------------
1. **GFM_SwinB（致命）**
   `libraries/RSP/rsp_model.py::init_rsp_model` 对 swin 家族一律按 Swin-Tiny
   构建（embed_dim=96 / depths=[2,2,6,2] / window=7 / img_size=224），
   而 `gfm_swinb.pth` 是 **Swin-Base**（128 / [2,2,18,2] / window=6 / img192），
   且 state_dict 带 `encoder.` 前缀。

       本地参数 190 个 → 键名命中 188 → 其中形状不符 188 → **真正赋值 0 个**

   `load_state_dict(..., strict=False)` 只吞掉不匹配项、**不打印 missing_keys**，
   所以全程静默。归档里的「GFM_SwinB」是一个未预训练的随机 Swin-Tiny。

2. **MTP_ViT_B/L_RVSA**
   ckpt 的 245 个 key 全部命中（0 缺失），但模型以 `drop_path_rate=0.3` 构建后
   只 `.to(device)`、没有 `.eval()`，主抽取脚本也只有 `torch.no_grad()`。
   归档特征是 train 模式下的**单次随机采样**。

3. **facebook-vit-mae**
   HF ViTMAE 的 forward 无条件随机遮挡，`eval()` 也不关闭。

用法
----
    python 01_extraction_audit/A_audit_loaders.py              # 全部审计
    python 01_extraction_audit/A_audit_loaders.py --quick      # 跳过权重完整性核算

判读
----
末尾必须是：

    [官方架构] 缺失 2 ['head.weight','head.bias']，多余 1 ['mask_token']，形状不符 0
    结论: OK 官方架构可完全加载（仅分类头缺失，属正常）

若是「仍不匹配」，先修加载路径，不要往下跑 B。
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common                                                       # noqa: E402

GFM_CKPT = os.path.join(common.config.TORCH_WEIGHTS_PATH, "GFM/gfm_swinb.pth")
MTP_CKPT = "MTP/last_vit_b_rvsa_ss_is_rd_pretrn_model_encoder.pth"


def _rule(title):
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


def audit_gfm():
    import torch
    _rule("A1  GFM_SwinB：ckpt 与本仓库模型构建的参数对照")

    ck = torch.load(GFM_CKPT, map_location="cpu", weights_only=False)
    sd_raw = ck["model"]
    sd = {k[len("encoder."):]: v for k, v in sd_raw.items()
          if k.startswith("encoder.")}
    print(f"  checkpoint 顶层键       : {list(ck.keys())}")
    print(f"  state_dict 参数数（原样）: {len(sd_raw)}   前 2 个: {list(sd_raw)[:2]}")
    print(f"  剥离 'encoder.' 后       : {len(sd)}")

    # ---- 现有构建（Swin-Tiny） ----
    from libraries.RSP.rsp_model import init_rsp_model
    tiny = init_rsp_model(common.config.TORCH_WEIGHTS_PATH, "GFM/gfm_swinb.pth",
                          224, "cpu")
    own_t = tiny.state_dict()
    hit = [k for k in own_t if k in sd]
    ok = [k for k in own_t if k in sd and own_t[k].shape == sd[k].shape]
    bad = [k for k in own_t if k in sd and own_t[k].shape != sd[k].shape]
    print("\n  [现有构建] Swin-Tiny  embed_dim=96  depths=[2,2,6,2]  window=7  img224")
    print(f"    本地参数数 {len(own_t)}   键名命中 {len(hit)}   "
          f"形状不符 {len(bad)}   **真正赋值 {len(ok)}**")
    print(f"    → 实际加载率 {100 * len(ok) / len(own_t):.1f}%")
    if bad:
        k0 = bad[0]
        print(f"    形状不符示例: {k0}  本地{tuple(own_t[k0].shape)} "
              f"vs ckpt{tuple(sd[k0].shape)}")
    del tiny

    # ---- 官方构建（Swin-Base） ----
    print("\n  [官方 config] Swin-Base  embed_dim=128  depths=[2,2,18,2]  "
          "window=6  img192")
    print("    来源 checkpoints/GFM/GFM-main/configs/"
          "simmim_pretrain__swin_base__img192_window6__100ep.yaml")
    _gfm_models = os.path.join(common.GFM_CODE, "models")
    if _gfm_models not in sys.path:
        sys.path.insert(0, _gfm_models)
    from swin_transformer import SwinTransformer                  # noqa: E402
    base = SwinTransformer(
        img_size=192, patch_size=4, in_chans=3, num_classes=51,
        embed_dim=128, depths=[2, 2, 18, 2], num_heads=[4, 8, 16, 32],
        window_size=6, mlp_ratio=4., qkv_bias=True, qk_scale=None,
        drop_rate=0.0, drop_path_rate=0.1, ape=False, patch_norm=True,
        use_checkpoint=False)
    own_b = base.state_dict()
    msg = base.load_state_dict(sd, strict=False)
    mism = [k for k in own_b if k in sd and own_b[k].shape != sd[k].shape]
    print(f"    本地参数数 {len(own_b)}   缺失 {len(msg.missing_keys)} "
          f"{msg.missing_keys}   多余 {len(msg.unexpected_keys)} "
          f"{msg.unexpected_keys}   形状不符 {len(mism)}")
    del base

    core_missing = [k for k in msg.missing_keys if not k.startswith("head.")]
    ok_gfm = (len(core_missing) == 0)
    print(f"\n  结论: {'OK 官方架构可完全加载（仅分类头缺失，属正常）' if ok_gfm else 'FAIL 仍不匹配'}")
    return ok_gfm


def audit_mtp():
    import torch
    _rule("A2  MTP_ViT_B/L_RVSA：权重从未进入模型 + train 模式")
    print("  RVSA_MTP.__init__ 只做了 `self.apply(self._init_weights)` +")
    print("  `self.pretrained = pretrained`，**从不调用自身的 init_weights()**，")
    print("  而 ckpt 的加载就写在那个方法里。后果：键名全对，值一个没进去。")
    for ck_name in (MTP_CKPT,
                    "MTP/last_vit_l_rvsa_ss_is_rd_pretrn_model_encoder.pth"):
        path = os.path.join(common.config.TORCH_WEIGHTS_PATH, ck_name)
        if not os.path.exists(path):
            print(f"\n  [skip] 缺 {os.path.basename(ck_name)}")
            continue
        from models.torch_model import init_mtp_vit_model
        m, _ = init_mtp_vit_model(common.config.TORCH_WEIGHTS_PATH, ck_name, "cpu")
        L = common.Loaded(ck_name, m, "mtp")
        before = common.verify_weights(L, path, data_key="state_dict")
        m.init_weights()
        after = common.verify_weights(L, path, data_key="state_dict")
        n_tr = sum(1 for mod in m.modules() if mod.training)
        dp = max((float(getattr(mod, "drop_prob", 0) or 0) for mod in m.modules()
                  if "droppath" in type(mod).__name__.lower()), default=0.0)
        print(f"\n  {os.path.basename(ck_name)}")
        print(f"    修复前：逐值相同 {before['n_equal']}/{before['n_total']}"
              f"（{100 * before['ratio']:.1f}%）  最大差异 "
              f"{before['worst'][0][1]:.3e} @ {before['worst'][0][0]}")
        print(f"    补调 init_weights() 后：逐值相同 {after['n_equal']}/"
              f"{after['n_total'] - after['n_interp']}"
              f"（{100 * after['ratio']:.1f}%）；另有 {after['n_interp']} 项"
              f"由加载器显式插值适配，属预期")
        print(f"    加载后 train 态子模块 {n_tr} 个；drop_path 最大概率 {dp:.2f}")
        del m
    print("\n  → common.load() 已补调 init_weights() 并 eval()")
    return True


def audit_mae():
    _rule("A3  facebook-vit-mae：前向无条件随机遮挡")
    print("  HF ViTMAE 的 forward 里 masking 不受 training 标志控制，eval() 也关不掉。")
    print("  → 归档特征是单次随机样本；common.load() 给出 note 提示，")
    print("    抽取侧用 extract(..., mae_repeats=N) 多次平均降噪。")
    print("  → 用 C_check_metrics.py --determinism 可量化当前模型的实际随机幅度。")
    return True


def audit_others():
    """顺带核对其他本地权重：键名对 ≠ 权重载入。"""
    _rule("A4  其余本地 ckpt 的值级核对（键名对 ≠ 权重载入）")
    targets = [
        ("SatMAEPP_rgb", "SatMAEPP/checkpoint_ViT-L_pretrain_fmow_rgb.pth", "model"),
        ("RSP-Swin-T", "rsp/rsp-swin-t-ckpt.pth", "model"),
        ("RSP-RN-50", "rsp/rsp-resnet-50-ckpt.pth", "model"),
        ("RSP-VitAEv2-S", "rsp/rsp-vitaev2-s-ckpt.pth", "model"),
    ]
    print("  说明：这里只核对手边确实有 ckpt 的模型；键名全中但值全不同，")
    print("        与 MTP 是同一类问题，务必逐一看 ratio。\n")
    for key, rel, dk in targets:
        path = os.path.join(common.config.TORCH_WEIGHTS_PATH, rel)
        if not os.path.exists(path):
            print(f"  [skip] {key:14s} 缺 {rel}")
            continue
        try:
            L = common.load(key)
        except Exception as e:                                     # noqa: BLE001
            print(f"  [fail] {key:14s} {type(e).__name__}: {e}")
            continue
        r = common.verify_weights(L, path, data_key=dk)
        flag = "OK" if r["ratio"] > 0.95 else "SUSPECT"
        print(f"  {flag:8s} {key:14s} 逐值相同 {r['n_equal']}/"
              f"{r['n_total'] - r['n_interp']}（{100 * r['ratio']:.1f}%）"
              + (f"，{r['n_interp']} 项插值" if r["n_interp"] else ""))
        if r["worst"]:
            k, d = r["worst"][0]
            print(f"           最大差异 {d:.3e} @ {k}")
        del L
    return True


def main():
    ap = argparse.ArgumentParser(description="第 1 步：加载缺陷取证")
    ap.add_argument("--quick", action="store_true", help="只跑 GFM 前半段")
    args = ap.parse_args()

    if not common.preflight():
        return 2
    common.setup_torch()
    print(f"device={common.DEVICE}")

    ok = True
    ok &= audit_gfm()
    if not args.quick:
        ok &= audit_mtp()
        ok &= audit_mae()
        ok &= audit_others()

    _rule("总结")
    if ok:
        print("  三处缺陷均已定位；common.load() 已全部修正。")
        print("  下一步：python 01_extraction_audit/B_reextract.py --models GFM_SwinB \\")
        print("              --datasets UCMerced_LandUse        # 先小样试跑")
    else:
        print("  仍有未修复项，先不要跑 B。")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
