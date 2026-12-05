import torch
from PIL import Image
from torchvision import transforms

from libraries.MTP import RVSA_MTP

device = "cuda" if torch.cuda.is_available() else "cpu"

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
batch = torch.stack(batch_tensors).to(device)

# vit_l_mae_path = r"G:\98_MLLMModels\hub\checkpoints\MTP\vit-l-mae-checkpoint-1599.pth"
# mtp_model = RVSA_MTP(
#     img_size=224,
#     patch_size=16,
#     drop_path_rate=0.3,
#     out_indices=[7, 11, 15, 23],
#     embed_dim=1024,
#     depth=24,
#     num_heads=16,
#     mlp_ratio=4,
#     qkv_bias=True,
#     qk_scale=None,
#     drop_rate=0.,
#     attn_drop_rate=0.,
#     use_checkpoint=False,
#     use_abs_pos_emb=True,
#     interval=6,
#     frozen_stages=-1,
#     pretrained=vit_l_mae_path)

vit_b_rvsa_path = r"G:\98_MLLMModels\hub\checkpoints\MTP\last_vit_b_rvsa_ss_is_rd_pretrn_model_encoder.pth"
mtp_model = RVSA_MTP(
    img_size=224,
    patch_size=16,
    drop_path_rate=0.3,
    out_indices=[3, 5, 7, 11],
    embed_dim=768,
    depth=12,
    num_heads=12,
    mlp_ratio=4,
    qkv_bias=True,
    qk_scale=None,
    drop_rate=0.,
    attn_drop_rate=0.,
    use_checkpoint=False,
    use_abs_pos_emb=True,
    frozen_stages=-1,
    pretrained=vit_b_rvsa_path).to(device)
#
# vit_l_rvsa_path = r"G:\98_MLLMModels\hub\checkpoints\MTP\last_vit_l_rvsa_ss_is_rd_pretrn_model_encoder.pth"
# mtp_model = RVSA_MTP(
#     img_size=224,
#     patch_size=16,
#     drop_path_rate=0.3,
#     out_indices=[7, 11, 15, 23],
#     embed_dim=1024,
#     depth=24,
#     num_heads=16,
#     mlp_ratio=4,
#     qkv_bias=True,
#     qk_scale=None,
#     interval=6,
#     frozen_stages=-1,
#     pretrained=vit_l_rvsa_path)
#
# internimage_xl_path = r"G:\98_MLLMModels\hub\checkpoints\MTP\last_internimage_xl_ss_is_rd_pretrn_model_encoder.pth"
# mtp_model = InternImage(
#     core_op='DCNv3',
#     channels=192,
#     depths=[5, 5, 24, 5],
#     groups=[12, 24, 48, 96],
#     mlp_ratio=4.,
#     drop_path_rate=0.2,
#     norm_layer='LN',
#     layer_scale=1e-5,
#     offset_scale=2.0,
#     post_norm=True,
#     with_cp=False,
#     out_indices=(0, 1, 2, 3),
#     pretrained=internimage_xl_path)
#
# input = torch.Tensor(2, 3, 224, 224).cuda()

xxx = mtp_model.forward_features(batch)
print(xxx[0].shape)
