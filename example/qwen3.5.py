from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

# default: Load the model on the available device(s)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    "G:/98_MLLMModels/huggingface/Qwen/Qwen3.5-0.8B", dtype="auto", device_map="auto"
)

# We recommend enabling flash_attention_2 for better acceleration and memory saving, especially in multi-image and video scenarios.
# model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
#     "Qwen/Qwen2.5-VL-3B-Instruct",
#     torch_dtype=torch.bfloat16,
#     attn_implementation="flash_attention_2",
#     device_map="auto",
# )

# default processer
processor = AutoProcessor.from_pretrained("G:/98_MLLMModels/huggingface/Qwen/Qwen3.5-0.8B")

# The default range for the number of visual tokens per image in the model is 4-16384.
# You can set min_pixels and max_pixels according to your needs, such as a token range of 256-1280, to balance performance and cost.
# min_pixels = 256*28*28
# max_pixels = 1280*28*28
# processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct", min_pixels=min_pixels, max_pixels=max_pixels)

# messages = [
#     {
#         "role": "user",
#         "content": [
#             {
#                 "type": "image",
#                 "image": "G:/02_PaperData/20251102_MLLMGeneralizationEvaluation/AID/Airport/airport_1.jpg",
#             },
#             {"type": "text", "text": "Describe this image."},
#         ],
#     }
# ]

MLLM_PROMPT_TEMPLATE = (
    "这是一张遥感图像。请判断这张图像中的主要场景类型。"
    "选项: {class_list}。请只回答一个词，不要回答其他结果，并且结果中不要添加换行符等内容。"
)

class_list = "Airport, BareLand, BaseballField, Commercial, Desert, Farmland"
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "G:/02_PaperData/20251102_MLLMGeneralizationEvaluation/AID/Airport/airport_1.jpg"},  # 直接传入PIL图像
            {
                "type": "text",
                "text": MLLM_PROMPT_TEMPLATE.format(class_list=class_list)
            },
        ],
    }
]

# Preparation for inference
text = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(
    text=[text],
    images=image_inputs,
    videos=video_inputs,
    padding=True,
    return_tensors="pt",
)
inputs = inputs.to("cuda")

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
output_text = output_text[0]
output_text_clean = [text.strip() for text in output_text]
print(output_text_clean)
# 如果结果中包括换行符，则去掉

image_features = model.get_image_features(
    pixel_values=inputs["pixel_values"],
    image_grid_thw=inputs.get("image_grid_thw", None)  # 非必需，但建议传入
)[0]

print(f"特征形状: {image_features.shape}")  # 例如: [batch_size, num_patches, 1024]
global_feat = image_features / (image_features.norm(dim=-1, keepdim=True) + 1e-8)
all_image_features = []  # 收集全局图像特征（配置项控制）
all_image_features.append(global_feat.detach().float().cpu().numpy())
