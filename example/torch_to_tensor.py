import torch
from safetensors.torch import save_file
import os

ckpt_path = r"G:\98_MLLMModels\huggingface\microsoft\swinv2-large-patch4-window12-192-22k"
bin_path = os.path.join(ckpt_path, "pytorch_model.bin")
safetensors_path = os.path.join(ckpt_path, "model.safetensors")

if not os.path.exists(safetensors_path):
    print("Converting pytorch_model.bin to model.safetensors ...")
    state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
    save_file(state_dict, safetensors_path)
    print("Done.")
else:
    print("model.safetensors already exists, skip conversion.")