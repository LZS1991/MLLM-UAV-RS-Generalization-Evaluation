import os
from collections import defaultdict

import timm
import torch
from PIL import Image
from timm.utils import AttentionExtract
from torchvision import transforms

from RSP.ViTAE_Window_NoShift import ViTAE_Window_NoShift_12_basic_stages4_14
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

model_name = "rsp/rsp-vitaev2-s-ckpt.pth"
model_type = model_name.split("/")[-1].replace(".pth", "")
weight_path = os.path.join(TORCH_WEIGHTS_PATH, model_name)
model = ViTAE_Window_NoShift_12_basic_stages4_14(pretrained=True, img_size=IMAGE_SIZE, num_classes=51, window_size=7,
                                                 model_ckpt_path=weight_path)

for name, module in model.named_modules():
    if 'attn' in name.lower() or 'attention' in name.lower():
        print(f"{name}: {type(module).__name__}")

model = model.to(device)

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

model.eval()

# 存储注意力图
attention_maps = defaultdict(list)

def get_attention_hook(name):
    def hook(module, input, output):
        # 假设注意力模块返回 (attn_output, attn_weights)
        # 或者 output 就是注意力权重，需根据你的 Attention 类调整
        if isinstance(output, tuple) and len(output) > 1:
            attn = output[1]  # 注意力权重
        else:
            # 如果注意力权重在模块内部，需要修改 Attention 类的 forward 返回它
            attn = getattr(module, 'last_attn', None)
        if attn is not None:
            attention_maps[name].append(attn.detach())
    return hook

# 注册 hook
handles = []
for name, module in model.named_modules():
    if 'attn' in name.lower() and isinstance(module, torch.nn.Module):
        handles.append(module.register_forward_hook(get_attention_hook(name)))

# 前向传播
with torch.no_grad():
    out = model(batch)

# 清理 hooks
for h in handles:
    h.remove()

# 查看结果
for name, attn_list in attention_maps.items():
    print(f"{name}: {attn_list[0].shape}")

print("---------")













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


