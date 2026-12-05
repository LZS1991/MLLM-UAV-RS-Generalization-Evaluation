# default: Load the model on the available device(s)
import torch

from models.vision_language_model import VisionLanguageModel
from data.processors import get_tokenizer, get_image_processor, get_image_string
from PIL import Image

if torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

image_path = "G:/02_PaperData/20251102_MLLMGeneralizationEvaluation/AID/Airport/airport_1.jpg"
model = VisionLanguageModel.from_pretrained(
    "G:/98_MLLMModels/huggingface/AI-ModelScope/nanoVLM")
model.eval()

# Get tokenizer and image processor from model config if not provided
tokenizer = get_tokenizer(model.cfg.lm_tokenizer, model.cfg.vlm_extra_tokens, model.cfg.lm_chat_template)
resize_to_max_side_len = False
if hasattr(model.cfg, "resize_to_max_side_len"):
    resize_to_max_side_len = model.cfg.resize_to_max_side_len
image_processor = get_image_processor(model.cfg.max_img_size, model.cfg.vit_img_size, resize_to_max_side_len)

img = Image.open(image_path).convert("RGB")
processed_image, splitted_image_ratio = image_processor(img)
if not hasattr(tokenizer, "global_image_token") and splitted_image_ratio[0] * splitted_image_ratio[1] == len(
        processed_image) - 1:
    # If the tokenizer doesn't have a global image token, but the processor generated it, remove it
    processed_image = processed_image[1:]

image_string = get_image_string(tokenizer, [splitted_image_ratio], model.cfg.mp_image_token_length)

MLLM_PROMPT_TEMPLATE = (
    "这是一张遥感图像。请判断这张图像中的主要场景类型。"
    "选项: {class_list}。请只回答一个词，不要回答其他结果，并且结果中不要添加换行符等内容。"
)

class_list = "Airport, BareLand, BaseballField, Commercial, Desert, Farmland"
messages = [{"role": "user", "content": MLLM_PROMPT_TEMPLATE.format(class_list=class_list)}]

encoded_prompt = tokenizer.apply_chat_template([messages], tokenize=True, add_generation_prompt=True)
tokens = torch.tensor(encoded_prompt).to(device)
img_t = processed_image.to(device)

for i in range(5):
    gen = model.generate(tokens, img_t, max_new_tokens=300)
    out = tokenizer.batch_decode(gen, skip_special_tokens=True)[0]

    if  torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_vram_bytes = torch.cuda.max_memory_allocated(device)
        peak_vram_mb = peak_vram_bytes / (1024 ** 2)
        current_vram_bytes = torch.cuda.memory_allocated(device)
        current_vram_mb = current_vram_bytes / (1024 ** 2)
        print(f"  >> Generation {i + 1}: {out}")
        print(f"     VRAM - Peak: {peak_vram_mb:.2f} MB, Current: {current_vram_mb:.2f} MB")
    else:
        print(f"  >> Generation {i + 1}: {out}")
