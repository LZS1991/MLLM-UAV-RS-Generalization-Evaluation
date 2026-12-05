import torch
from PIL import Image
from torchvision import transforms

from libraries.RSP.swin_transformer import SwinTransformer

model = SwinTransformer(img_size=224,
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
ckpt_path = "G:/98_MLLMModels/hub/checkpoints/GFM/gfm.pth"
swin_state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]
model.load_state_dict(swin_state_dict, strict=False)

image_paths = [
    "G:/02_PaperData/20251102_MLLMGeneralizationEvaluation/AID/Airport/airport_1.jpg",
    "G:/02_PaperData/20251102_MLLMGeneralizationEvaluation/AID/Airport/airport_2.jpg",
]

# 批量处理所有图像
batch_tensors = []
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
for path in image_paths:
    img = Image.open(path).convert('RGB')   # 确保 RGB
    tensor = transform(img)          # 输出形状 (C, H, W)
    batch_tensors.append(tensor)

# 沿 batch 维度堆叠，得到 (B, C, H, W)
batch = torch.stack(batch_tensors)

xxx = model.forward_features(batch)
print(xxx)