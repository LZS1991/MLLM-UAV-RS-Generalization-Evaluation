import os
import torch
from PIL import Image
from transformers import ViTImageProcessor, ViTModel

# 设备配置
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. 加载原始图像（无需提前做任何张量转换）
image_path = "G:/02_PaperData/20251102_MLLMGeneralizationEvaluation/AID/Airport/airport_1.jpg"
image = Image.open(image_path).convert('RGB')  # 确保RGB格式，避免单通道/四通道问题

# 2. 配置模型路径
torch_weights_dir = "G:/98_MLLMModels/huggingface/"
model_name = "google/google-vit-base-patch16-224-in21k"
weight_path = os.path.join(torch_weights_dir, model_name)

# 3. 初始化processor和model（processor内置所有预处理逻辑）
processor = ViTImageProcessor.from_pretrained(
    weight_path,
    image_size=224,  # 自定义尺寸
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

# 4. 使用processor处理原始PIL图像（自动完成Resize、ToTensor、Normalize）
inputs = processor(
    images=image,
    return_tensors="pt"  # 返回PyTorch张量
).to(device)  # 张量移到GPU/CPU

# 5. 模型推理
with torch.no_grad():  # 推理阶段禁用梯度，节省显存
    outputs = model(**inputs)

# 6. 获取输出特征
last_hidden_states = outputs.last_hidden_state
print("Last hidden states shape:", last_hidden_states.shape)  # 输出: [1, 197, 768] (16x16 patch的vit-base特征维度)