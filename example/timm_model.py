from urllib.request import urlopen

import torch
from PIL import Image
import timm
from torchvision import transforms

image_paths = [
    "G:/02_PaperData/20251102_MLLMGeneralizationEvaluation/AID/Airport/airport_1.jpg",
    "G:/02_PaperData/20251102_MLLMGeneralizationEvaluation/AID/Airport/airport_2.jpg",
]

# 1. 先创建带分类头的模型并加载权重
model = timm.create_model(
    'deit3_base_patch16_224.fb_in1k',
    pretrained=False,
    checkpoint_path="G:/98_MLLMModels/huggingface/timm/deit3_base_patch16_224.fb_in1k/model.safetensors",
    cache_dir="G:/98_MLLMModels/huggingface",
)

model = model.eval()

# get model specific transforms (normalization, resize)
data_config = timm.data.resolve_model_data_config(model)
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
output = model.forward_features(batch)
print(output.shape)

# from urllib.request import urlopen
# from PIL import Image
# import timm
#
# img = Image.open(urlopen(
#     'https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/beignets-task-guide.png'
# ))
#
# model = timm.create_model(
#     'deit3_base_patch16_224.fb_in1k',
#     pretrained=True,
#     num_classes=0,  # remove classifier nn.Linear
# )
# model = model.eval()
#
# # get model specific transforms (normalization, resize)
# data_config = timm.data.resolve_model_data_config(model)
# transforms = timm.data.create_transform(**data_config, is_training=False)
#
# output = model(transforms(img).unsqueeze(0))  # output is (batch_size, num_features) shaped tensor
#
# # or equivalently (without needing to set num_classes=0)
#
# output = model.forward_features(transforms(img).unsqueeze(0))
# # output is unpooled, a (1, 197, 768) shaped tensor
#
# output = model.forward_head(output, pre_logits=True)
# # output is a (1, num_features) shaped tensor
