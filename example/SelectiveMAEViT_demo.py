import os

import timm
import torch
from PIL import Image
from timm.utils import AttentionExtract
from torchvision import transforms
from torch_model import SelectiveMAEViT
from utils.config import Config

IMAGE_SIZE = 224
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
PATCH_SIZE = 16
NUM_FEATURES = 512  # 模型输出特征维度

config = Config()
TORCH_WEIGHTS_PATH = config.TORCH_WEIGHTS_PATH

device = "cuda" if torch.cuda.is_available() else "cpu"

timm.layers.set_fused_attn(False)

model_name = "initiacms/SelectiveMAE/vit-base-opticalrs4m.pth"
model_type = model_name.split("/")[-1].replace(".pth", "")
weight_path = os.path.join(TORCH_WEIGHTS_PATH, model_name)
model = SelectiveMAEViT(model_type=model_type, weight_path=weight_path,
                        image_size=IMAGE_SIZE).to(device)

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
    img = Image.open(path).convert('RGB')  # 确保 RGB
    tensor = transform(img)  # 输出形状 (C, H, W)
    batch_tensors.append(tensor)

# 沿 batch 维度堆叠，得到 (B, C, H, W)
batch = torch.stack(batch_tensors).to(device)

attention_extractor = AttentionExtract(model.selective_mae_vit)

outputs = attention_extractor(batch)

# 构建一个tuple
all_attentions = []
for name, tensor in outputs.items():
    # 添加tensor
    all_attentions.append( tensor)

for layer_idx, attn in enumerate(all_attentions):
    print(f"Layer {layer_idx}:")


print("***")


