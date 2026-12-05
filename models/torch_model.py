import os
from functools import partial

import timm
import torch
import torch.nn as nn
from transformers import ViTImageProcessor, ViTModel, AutoImageProcessor, ConvNextV2ForImageClassification, AutoModel, \
    BeitImageProcessor, BeitForImageClassification, AutoModelForImageClassification, ViTMAEForPreTraining

# 注意: satlaspretrain_models 是 models/satlaspretrain_models 下的本地包,
# 依赖 models/ 在 sys.path 中。为避免未使用 satlas 模型的脚本在导入本模块时
# 在 init_satlas_sentinel2_model 内延迟导入，避免 ModuleNotFoundError。
from libraries.MTP.vit_rvsa_mtp import RVSA_MTP
from libraries.SelectiveMAE.models_vit import VisionTransformer
from libraries.satmae_pp import SatMAEPPVisionTransformer


def init_torch_model(torch_weights_dir, model_name):
    torch_model = torch.hub.load(torch_weights_dir, model_name, pretrained=True, flash_attn=False)
    return torch_model


def init_trasformers_model(torch_weights_dir, model_name, image_size, device):
    weight_path = str(os.path.join(torch_weights_dir, model_name))
    processor = ViTImageProcessor.from_pretrained(
        weight_path,
        image_size=image_size,  # 自定义尺寸
        do_resize=True,
        do_normalize=True,
        cache_dir=torch_weights_dir,
        local_files_only=True
    )
    model = ViTModel.from_pretrained(
        weight_path,
        cache_dir=torch_weights_dir,
        local_files_only=True
    ).to(device)
    return model, processor


def init_transformers_model(torch_weights_dir, model_name, image_size, device):
    weight_path = str(os.path.join(torch_weights_dir, model_name))
    processor, model = None, None
    if "convnext" in model_name.lower():
        processor = AutoImageProcessor.from_pretrained(weight_path, image_size=image_size, do_resize=True)
        model = ConvNextV2ForImageClassification.from_pretrained(weight_path, output_hidden_states=True).to(device)
    elif "google-vit" in model_name.lower():
        processor = ViTImageProcessor.from_pretrained(weight_path, image_size=image_size, do_resize=True,
                                                      do_normalize=True, cache_dir=torch_weights_dir,
                                                      local_files_only=True, output_attentions=True)
        model = ViTModel.from_pretrained(weight_path, cache_dir=torch_weights_dir, local_files_only=True,
                                         output_attentions=True, output_hidden_states=True).to(device)
    elif "siglip2" in model_name.lower():
        processor = AutoImageProcessor.from_pretrained(weight_path, image_size=image_size, do_resize=True)
        model = AutoModel.from_pretrained(weight_path, output_hidden_states=True).to(device)
    elif "beit" in model_name.lower():
        processor = BeitImageProcessor.from_pretrained(weight_path, image_size=image_size, do_resize=True)
        model = BeitForImageClassification.from_pretrained(weight_path, output_hidden_states=True, output_attentions=True).to(device)
    elif "swinv2" in model_name.lower():
        processor = AutoImageProcessor.from_pretrained(weight_path, image_size=image_size, do_resize=True)
        model = AutoModelForImageClassification.from_pretrained(weight_path, output_hidden_states=True).to(device)
    elif "vit-mae" in model_name.lower():
        processor = AutoImageProcessor.from_pretrained(weight_path, image_size=image_size, do_resize=True,
                                                       use_fast=True)
        model = ViTMAEForPreTraining.from_pretrained(weight_path, output_hidden_states=True, output_attentions=True).to(device)
    else:
        return None, None

    return model, processor


def init_timm_model(torch_weights_dir, model_name, image_size, device):
    weight_path = str(os.path.join(torch_weights_dir, "timm", model_name, "model.safetensors"))

    timm.layers.set_fused_attn(False)
    model = timm.create_model(
        model_name,
        pretrained=False,
        checkpoint_path=weight_path,
        cache_dir=torch_weights_dir,
        # num_classes=0,  # remove classifier nn.Linear
    ).to(device)

    return model, None


def init_satlas_sentinel2_model(torch_weights_dir, model_name, image_size=None, device=None):
    # 延迟导入 satlaspretrain_models(本地包), 仅在使用 satlas/sentinel2/aerial 模型时才需要。
    import satlaspretrain_models
    weight_path = str(os.path.join(torch_weights_dir, model_name))
    weights_manager = satlaspretrain_models.Weights()
    model_identifier = "Sentinel2_SwinB_MI_RGB"
    if "sentinel2_swinb_si_rgb" in model_name:
        model_identifier = "Sentinel2_SwinB_SI_RGB"
    elif "sentinel2_swinb_mi_ms" in model_name:
        model_identifier = "Sentinel2_SwinB_MI_MS"
    elif "sentinel2_swinb_si_ms" in model_name:
        model_identifier = "Sentinel2_SwinB_SI_MS"
    elif "aerial_swinb_si" in model_name:
        model_identifier = "Aerial_SwinB_SI"
    elif "aerial_swinb_mi" in model_name:
        model_identifier = "Aerial_SwinB_MI"

    model = weights_manager.get_pretrained_model(model_identifier=model_identifier, model_path=weight_path).to(device)

    return model, None


def init_mtp_vit_model(torch_weights_dir, model_name, device, out_indices=None):
    embed_dim = 768
    depth = 12
    num_heads = 12
    mlp_ratio = 4
    qkv_bias = True
    qk_scale = None
    drop_rate = 0.
    attn_drop_rate = 0.
    use_checkpoint = False
    use_abs_pos_emb = True
    frozen_stages = -1
    interval = 3
    if "vit_l" in model_name:
        embed_dim = 1024
        depth = 24
        num_heads = 16
        frozen_stages = -1
        interval = 6
    model_ckpt_path = os.path.join(torch_weights_dir, model_name)
    mtp_model = RVSA_MTP(
        img_size=224,
        patch_size=16,
        drop_path_rate=0.3,
        out_indices=out_indices,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        qkv_bias=qkv_bias,
        qk_scale=qk_scale,
        drop_rate=drop_rate,
        attn_drop_rate=attn_drop_rate,
        use_checkpoint=use_checkpoint,
        use_abs_pos_emb=use_abs_pos_emb,
        interval=interval,
        frozen_stages=frozen_stages,
        pretrained=model_ckpt_path)
    return mtp_model, None


def init_satmae_pp_model(torch_weights_dir, model_name, device, out_indices=None):
    model = SatMAEPPVisionTransformer(out_indices=out_indices, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4,
                                      qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))

    model_ckpt_path = os.path.join(torch_weights_dir, model_name)
    model_state_dict = torch.load(model_ckpt_path, map_location="cpu", weights_only=False)["model"]
    model.load_state_dict(model_state_dict, strict=False)

    return model, None


class SelectiveMAEViT(nn.Module):

    def __init__(
            self,
            model_type=None,
            weight_path=None,
            image_size=224,
            out_indices=[5, 11, 17, 23],
            freeze=True
    ):
        super(SelectiveMAEViT, self).__init__()
        # self.out_indices = out_indices
        self.out_indices = 12

        if "base" in model_type:
            print("🔧 使用 SelectiveMAE ViT-Base 模型")
            self.selective_mae_vit = VisionTransformer(
                patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
                img_size=image_size,
                norm_layer=partial(nn.LayerNorm, eps=1e-6))
        elif "large" in model_type:
            print("🔧 使用 SelectiveMAE ViT-Large 模型")
            self.selective_mae_vit = VisionTransformer(
                patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4, qkv_bias=True,
                img_size=image_size,
                norm_layer=partial(nn.LayerNorm, eps=1e-6))
        else:
            raise ValueError(f"❌ 未知的模型类型: {model_type}")
        checkpoint = torch.load(weight_path, map_location='cpu')
        self.selective_mae_vit.load_state_dict(checkpoint["model"], strict=False)
        del checkpoint
        torch.cuda.empty_cache()

        if freeze:
            for param in self.selective_mae_vit.parameters():
                param.requires_grad = False

    def forward_features(self, x):  # should return a tuple
        outs = self.selective_mae_vit.get_intermediate_layers(
            x,
            n=self.out_indices,
            reshape=True
        )
        return tuple(outs)

    def forward(self, x):
        # 前向传播并返回所有层的特征（用于后续分析）
        x = self.selective_mae_vit(x)

        return x
