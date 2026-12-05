# --------------------------------------------------------
# References:
# MAE: https://github.com/facebookresearch/mae
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# DeiT: https://github.com/facebookresearch/deit
# --------------------------------------------------------

from functools import partial
import torch
import torch.nn as nn
from PIL import Image
from timm.models.vision_transformer import VisionTransformer
from torchvision import transforms

from util.pos_embed import get_2d_sincos_pos_embed


class SatMAEPPVisionTransformer(VisionTransformer):
    """ Vision Transformer with support for global average pooling
    """
    def __init__(self, global_pool=False, out_indices=[-1,], **kwargs):
        super(SatMAEPPVisionTransformer, self).__init__(**kwargs)

        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.patch_embed.num_patches ** .5),
                                            cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        self.global_pool = global_pool
        if self.global_pool:
            norm_layer = kwargs['norm_layer']
            embed_dim = kwargs['embed_dim']
            self.fc_norm = norm_layer(embed_dim)

            del self.norm  # remove the original norm
        self.out_indices = out_indices

    def forward_ms_features(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        results = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in self.out_indices:
                output = x[:, 1:, :]
                results.append(output)

        return results

    def forward_features(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for i, blk in enumerate(self.blocks):
            x = blk(x)

        output = x[:, 1:, :]

        return output


model = SatMAEPPVisionTransformer(out_indices=[5, 11, 17, 23], embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4, qkv_bias=True,
                              norm_layer=partial(nn.LayerNorm, eps=1e-6))
ckpt_path = "G:/98_MLLMModels/hub/checkpoints/SatMAEPP/checkpoint_ViT-L_pretrain_fmow_sentinel.pth"
model_state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]
model.load_state_dict(model_state_dict, strict=False)

image_paths = [
    "G:/02_PaperData/20251102_MLLMGeneralizationEvaluation/AID/Airport/airport_1.jpg",
    "G:/02_PaperData/20251102_MLLMGeneralizationEvaluation/AID/Airport/airport_2.jpg",
]

model = model.eval()

# get model specific transforms (normalization, resize)
IMAGE_SIZE = 224
PATCH_SIZE = 16
NUM_FEATURES = 512  # 模型输出特征维度
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)
])
# 批量处理所有图像
batch_tensors = []
for path in image_paths:
    img = Image.open(path).convert('RGB')   # 确保 RGB
    tensor = transform(img)          # 输出形状 (C, H, W)
    batch_tensors.append(tensor)

# 沿 batch 维度堆叠，得到 (B, C, H, W)
batch = torch.stack(batch_tensors)

xxx = model.forward_features(batch)
print(xxx)


