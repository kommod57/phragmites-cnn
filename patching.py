#imports 
import numpy as np # type: ignore
# from patchify import patchify # type: ignore
from PIL import Image # type: ignore
# import torch # type: ignore 
# import torch.nn as nn # type: ignore 
# import torch.optim as optim # type: ignore
# from torchvision import datasets, transformers, models # type: ignore
# from torch.utils.data import DataLoader # type: ignore
# import matplotlib as plt # type: ignore
import os
import re


#for patching
image_paths = 'C:/Users/gibso/OneDrive/Desktop/Phragmites_research/rankingclassification/phenocam_footage/'
image_paths = re.sub(r'\\','/', image_paths)

for image_path in os.scandir(image_paths):
    
    
    print(image_path)

    img = Image.open(image_path).convert('RGB')

    width, height = img.size

    print(f"Width: {width} pixels")
    print(f"Height: {height} pixels")

    print(img.size)
    # img = np.array(img)

    # patch_size = 256
    # stride = 256

    # patches = patchify(img, (patch_size, patch_size, 3), step=stride)

    # output_dir = f'C:/Users/gibso/OneDrive/Desktop/Phragmites_research/rankingclassification/phenocam_captcha/'
    # # output_dir = f'image{i}'
    # # os.makedirs(output_dir, exist_ok=True)

    # patch_num = 0
    # for i in range(patches.shape[0]):
    #     for j in range(patches.shape[1]):
    #         patch = patches[i, j, 0]
    #         patch_img = Image.fromarray(patch)
    #         patch_img.save(os.path.join(output_dir, f'patch_{patch_num}.png'))
    #         patch_num += 1
