import os
import json
import numpy as np
import cv2
from keras.preprocessing.image import load_img, img_to_array
import matplotlib.pyplot as plt

# --- Paths ---
image_path = "C:/Users/gibso/OneDrive/Desktop/Phragmites_research/Organized_Unet/preprocessed_drone_images/35_1024x1024.png"
mask_path = "C:/Users/gibso/OneDrive/Desktop/Phragmites_research/Organized_Unet/masked_drone_images/35_1024x1024_masked.json"

# --- Mask Generation (Normalized Binary Mask) ---
def create_mask_from_json(json_path, image_size=(1024, 1024)):
    with open(json_path, 'r') as file:
        data = json.load(file)

    mask = np.zeros((image_size[1], image_size[0]), dtype=np.uint8)
    for shape in data["shapes"]:
        points = np.array(shape["points"], dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [points], 255)
    return mask / 255.0

# --- Overlay Polygons on Image ---
def overlay_mask_on_image(image_array, json_path):
    with open(json_path, 'r') as file:
        data = json.load(file)

    # Make a copy to avoid altering original
    overlay = image_array.copy()

    for shape in data["shapes"]:
        points = np.array(shape["points"], dtype=np.int32).reshape((-1, 1, 2))
        # Draw filled polygon (optional transparency if using alpha blending)
        cv2.polylines(overlay, [points], isClosed=True, color=(255, 0, 0), thickness=2)  # Red outline

    return overlay

# --- Load Image and Masks ---
image = load_img(image_path, target_size=(1024, 1024))
image_array = img_to_array(image) / 255.0
image_array = (image_array * 255).astype(np.uint8)  # Convert back to 0–255 for OpenCV drawing

binary_mask = create_mask_from_json(mask_path, image_size=(1024, 1024))

# --- Generate Overlay ---
overlay_image = overlay_mask_on_image(image_array, mask_path)

# --- Visualization ---
plt.figure(figsize=(18, 6))

plt.subplot(3, 1, 1)
plt.imshow(image_array)
plt.title("Original Image")
plt.axis('off')

plt.subplot(3, 1, 2)
plt.imshow(binary_mask, cmap='gray')
plt.title("Binary Mask")
plt.axis('off')

plt.subplot(3, 1, 3)
plt.imshow(overlay_image)
plt.title("Final Product")
plt.axis('off')

plt.tight_layout()
plt.show()
