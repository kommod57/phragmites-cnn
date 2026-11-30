from torchvision import models #type: ignore
import os

# Load the model (this will download the weights if not already cached)

#vgg model
#model = models.vgg16(pretrained=True)

#densenet model
model = models.densenet121

# Torch uses this default cache path:
default_cache_path = os.path.expanduser('~/.cache/torch/hub/checkpoints')

# List all files in the checkpoint directory
print("Downloaded model files in:", default_cache_path)
for file_name in os.listdir(default_cache_path):
    if 'Dense' in file_name:
        print("Densenet checkpoint file path:", os.path.join(default_cache_path, file_name))