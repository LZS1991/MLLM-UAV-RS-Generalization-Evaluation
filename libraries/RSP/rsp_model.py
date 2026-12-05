# --------------------------------------------------------
# Swin Transformer
# Copyright (c) 2021 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Written by Ze Liu
# --------------------------------------------------------
import os
import torch

from .swin_transformer import SwinTransformer
#from .swin_mlp import SwinMLP
from .ViTAE_Window_NoShift.models import ViTAE_Window_NoShift_12_basic_stages4_14
from .resnet import resnet50

def init_rsp_model(torch_weights_dir, model_name, image_size, device):
    model_ckpt_path = os.path.join(torch_weights_dir, model_name)
    if "swin" in model_name:
        model = SwinTransformer(img_size=image_size,
                                num_classes=51,
                                patch_size=4,
                                in_chans=3,
                                embed_dim=96,
                                depths=[2, 2, 6, 2],
                                num_heads=[3, 6, 12, 24],
                                window_size=7,
                                mlp_ratio=4.,
                                qkv_bias=True,
                                qk_scale=None,
                                drop_rate=0.0,
                                drop_path_rate=0.1,
                                ape=False,
                                patch_norm=True,
                                use_checkpoint=False
                                )
        swin_state_dict = torch.load(model_ckpt_path, map_location="cpu", weights_only=False)["model"]
        model.load_state_dict(swin_state_dict, strict=False)
        print('Using SwinTransformer!')
    elif 'resnet' in model_name:
        model = resnet50(num_classes=51, pretrained=True, model_ckpt_path=model_ckpt_path)
        print('Using ResNet50!')
    elif 'vitaev2' in model_name:
        model = ViTAE_Window_NoShift_12_basic_stages4_14(pretrained=True, img_size=image_size, num_classes=51, window_size=7, model_ckpt_path=model_ckpt_path)
        print('Using VitAE_v2!')
        
    else:
        raise NotImplementedError(f"Unkown model: {model_name}")

    return model.to(device)
