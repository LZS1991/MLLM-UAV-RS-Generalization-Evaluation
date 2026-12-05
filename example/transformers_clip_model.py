import os.path

from PIL import Image
from transformers.image_utils import load_image

from transformers import AutoImageProcessor, ConvNextV2ForImageClassification, ViTForImageClassification, AutoModel, \
    BeitImageProcessor, BeitForImageClassification, AutoModelForImageClassification, CLIPImageProcessor
import torch

image_path = "G:/02_PaperData/20251102_MLLMGeneralizationEvaluation/AID/Airport/airport_1.jpg"
ckpt_dir = "G:/98_MLLMModels/huggingface/"
# model_repo = "facebook/deit-base-patch16-224"
# model_repo = "microsoft/swinv2-base-patch4-window16-256"
model_repo = "OpenGVLab/internimage_b_1k_224"
# model_repo = "facebook/vit-mae-base"
ckpt_path = os.path.join(ckpt_dir, model_repo)

preprocessor = CLIPImageProcessor.from_pretrained(ckpt_path)
model = AutoModel.from_pretrained(ckpt_path, output_hidden_states=True, trust_remote_code=True)

image = Image.open(image_path).convert('RGB')
inputs = preprocessor(images=[image], return_tensors="pt").pixel_values

# images = [Image.open(p).convert('RGB') for p in imgs]
# inputs = processor(images=images, return_tensors="pt").to(device)  # 张量移到GPU/CPU

with torch.no_grad():
    # logits = model(**inputs)
    logits = model(inputs)
print(logits.hidden_states[0].shape)
# last_hidden_state = logits.hidden_states[0]
# last_hidden_state = last_hidden_state.permute(0, 2, 3, 1).reshape(last_hidden_state.size(0), -1,
#                                                                   last_hidden_state.size(1))
# print(last_hidden_state.shape)

# with torch.no_grad():
#     image_embeddings = model.get_image_features(**inputs)
# print(image_embeddings.last_hidden_state.shape)
