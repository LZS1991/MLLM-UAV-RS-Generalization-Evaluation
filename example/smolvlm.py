import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.image_utils import load_image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# default: Load the model on the available device(s)
model = AutoModelForImageTextToText.from_pretrained(
    "G:/98_MLLMModels/huggingface/HuggingFaceTB/SmolVLM-256M-Instruct", dtype=torch.bfloat16, device_map="auto"
)

# default processer
processor = AutoProcessor.from_pretrained("G:/98_MLLMModels/huggingface/HuggingFaceTB/SmolVLM-256M-Instruct")

MLLM_PROMPT_TEMPLATE = (
    "This is a remote sensing image. Please select the main scene type in this image from options: {class_list}."
    "Please select with only one word, and it must be exactly one of the options, no other words are allowed."
)

class_list = "Airport, BareLand, BaseballField, Commercial, Desert, Farmland"
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image"},  # 直接传入PIL图像
            # {"type": "image", "image": "G:/02_PaperData/20251102_MLLMGeneralizationEvaluation/AID/Airport/airport_1.jpg"},  # 直接传入PIL图像
            {
                "type": "text",
                "text": MLLM_PROMPT_TEMPLATE.format(class_list=class_list)
            },
        ],
    }
]

# Preparation for inference
prompt = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)

image = load_image("G:/02_PaperData/20251102_MLLMGeneralizationEvaluation/AID/Airport/airport_1.jpg")
inputs = processor(text=prompt, images=[image], return_tensors="pt")
inputs = inputs.to(DEVICE)

# Inference: Generation of the output
generated_ids = model.generate(
    **inputs, max_new_tokens=16,
    # temperature=0.0,  # 零样本分类用确定性生成
    # top_p=1.0,
    # do_sample=False
)
generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)
print(output_text)

image_features = model.get_image_features(
    pixel_values=inputs["pixel_values"],
    image_grid_thw=inputs.get("image_grid_thw", None)  # 非必需，但建议传入
)[0]


print(f"特征形状: {image_features.shape}")  # 例如: [batch_size, num_patches, 1024]
global_feat = image_features / (image_features.norm(dim=-1, keepdim=True) + 1e-8)
all_image_features = []  # 收集全局图像特征（配置项控制）
all_image_features.append(global_feat.detach().float().cpu().numpy())
