import torch
from PIL import Image
from transformers import AutoModel, CLIPImageProcessor

# Replace 'model_name' with the appropriate model identifier
model_name = "G:/98_MLLMModels/NaturalFM/Shanghai_AI_Laboratory/internimage_b_1k_224"  # example model

# Prepare the image
image_path = 'G:/02_PaperData/20251102_MLLMGeneralizationEvaluation/AID/Airport/airport_1.jpg'
image_processor = CLIPImageProcessor.from_pretrained(pretrained_model_name_or_path=model_name)
image = Image.open(image_path)
image = image_processor(images=image, return_tensors='pt').pixel_values
print('image shape:', image.shape)

# Load the model as a backbone
model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
# 'hidden_states' contains the outputs from the 4 stages of the InternImage backbone
hidden_states = model(image).hidden_states