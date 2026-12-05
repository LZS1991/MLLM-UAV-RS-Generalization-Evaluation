import satlaspretrain_models
import torch
weights_manager = satlaspretrain_models.Weights()

model_path = "G:/98_MLLMModels/hub/checkpoints/satlas/sentinel2_swinb_mi_rgb.pth"
model = weights_manager.get_pretrained_model(model_identifier="Sentinel2_SwinB_MI_RGB", model_path = model_path)

# Expected input is a portion of a Sentinel-2 L1C TCI image.
# The 0-255 pixel values should be divided by 255 so they are 0-1.
# tensor = tci_image[None, :, :, :] / 255
tensor = torch.zeros((1, 3, 512, 512), dtype=torch.float32)

# Since we only loaded the backbone, it outputs feature maps from the Swin-v2-Base backbone.
output = model(tensor)
last_hidden_state = output[-1]
print(last_hidden_state.shape)
xxx = last_hidden_state.permute(0, 2, 3, 1).reshape(last_hidden_state.size(0), -1,
                                                                          last_hidden_state.size(1))
print(xxx.shape)

# [torch.Size([1, 128, 128, 128]), torch.Size([1, 256, 64, 64]), torch.Size([1, 512, 32, 32]), torch.Size([1, 1024, 16, 16])]