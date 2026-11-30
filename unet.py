"""
For the terminal:
Copy and paste: python unet.py "drone_images.tsv" 35 1024 1024 3 1

17: Refers to the picture file used (check the Images_library for available image identifiers).

1024 1024: These specify the desired dimensions for the output image.
If the last argument is 1, the image will be resized to exactly 1024 by 1024 pixels. However,
if the last argument is 0, the dimensions will default to a more manageable size of 256 by 256 pixels
to ensure smoother processing by the U-Net model, especially if RAM is limited.

3: This indicates how to transform the image:
   1: Invert colors of the image.
   2: Convert the image to black and white (grayscale).
   3: Keep the image in its original color (RGB).
   4: Adjust the image transparency. A value closer to 0 makes the image more transparent,
   while a value closer to 255 makes it more opaque.
   NOTE: If the final argument is 0, this value will ALWAYS be set to 3.

1: This refers to further image sizing settings being turned off. Set this value to 1 to enable custom image size settings.
If this value is 0: all of the images in our tsv file will be put through the unet model and the only other values that will matter
are 1024 1024 (which should be the same numbers in this scenario and preferably changed to 256 256 to help the unet model)
"""

import sys
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import numpy as np
import re
import os


image_dict = {}
images_path = sys.argv[1]

if not open(images_path):
    raise ValueError
with open(images_path, 'r') as image_library:
    header = image_library.readline()
    for line in image_library:
        line = line.rstrip('\n')
        line = re.split(r'\s+', line)
        image_dict[int(line[0])] = line[1]
print(image_dict)

operation_flag = sys.argv[1]





image_number = int(sys.argv[2]) #1 Image path
image_length = int(sys.argv[3]) #width
image_height = int(sys.argv[4]) #height
channels_RGBA = int(sys.argv[5]) #3
image_size_settings = int(sys.argv[6]) #1

# Load image
if image_number in image_dict:
    image_path = image_dict[image_number]
    image = Image.open(image_path)
else:
    raise ValueError(f"Invalid image number: {image_number}. Please provide a valid identifier.")

# Print the original dimensions of the image (margins)
original_width, original_height = image.size
print(f"Original image margins: Width = {original_width}, Height = {original_height}")


use_original_margins = False

if image_size_settings == 1:
    original_margins = input('Would you like to use the original image margins? (Y/N) ')
    if re.search(r"Y|y|Yes|yes|sure|SURE|YES|Sure", original_margins):
        print(f"Using original image margins: {original_width}x{original_height}")
        use_original_margins = True
        image_length, image_height = original_width, original_height  # Use original margins directly
    else:
        print(f"Margins set to {image_length}x{image_height}")
elif image_size_settings == 0:
    image_length, image_height = 1024, 1024
    print(f"Margins set to {image_length}x{image_height} as the default Unet margins. ")
else:
    raise ValueError("Invalid input. Expected: 1 for changing image size or 0 for keeping image size at 1024x1024")


def convert_channels_RGBA(image):
    image_rgb = image
    if channels_RGBA == 1:
        # Apply color inversion to grayscale image
        image_rgb = ImageOps.invert(image.convert('L'))

    elif channels_RGBA == 2:
        # Assuming the first channel is grayscale and the second is alpha
        grayscale_image = image.convert('L')  # Convert to grayscale
        alpha_channel = Image.new('L', image.size, 255)  # Create an alpha channel (fully opaque)
        image_rgb = Image.merge('LA', (grayscale_image, alpha_channel))  # Merge grayscale with alpha
    elif channels_RGBA == 3:
        image_rgb = image.convert('RGB')
    elif channels_RGBA == 4:
        image_rgb = image.convert('RGBA')
        pixels = list(image_rgb.getdata())
        A_val = input('What is your transparency? (0-255, where 0 = fully transparent, 255 = fully opaque) ')
        # Check if in range
        if not A_val.isdigit() or not (0 <= int(A_val) <= 255):
            raise ValueError("Please enter a value between 0 and 255. ")
        # modify channel A
        new_pixels = [(r, g, b, int(A_val)) for r, g, b, a in pixels]
        # Apply new data
        image_rgb.putdata(new_pixels)
    else:
        raise ValueError("Unsupported number of channels. Please select between 1 (invert), 2 (grayscale + alpha), 3 (RGB), or 4 (RGBA).")
    return image_rgb




# Calculate the aspect ratios
def crop_image(original_width, original_height, image_length, image_height, image_rbg):
    original_aspect_ratio = original_width / original_height
    target_aspect_ratio = image_length / image_height

    # Resize image maintaining the aspect ratio
    if original_aspect_ratio > target_aspect_ratio:
        # Image is wider than target, adjust height to fit
        new_height = image_height
        new_width = int(original_width * (image_height / original_height))
    else:
        # Image is taller than target, adjust width to fit
        new_width = image_length
        new_height = int(original_height * (image_length / original_width))

    # Resize the image to the new dimensions
    image_resized = image_rbg.resize((new_width, new_height), Image.LANCZOS)

    # Crop the image to the desired dimensions
    left = (new_width - image_length) / 2
    top = (new_height - image_height) / 2
    right = (new_width + image_length) / 2
    bottom = (new_height + image_height) / 2

    image_cropped = image_resized.crop((left, top, right, bottom))

    # Convert to NumPy array for further processing if needed
    image_array = np.array(image_cropped)

    return image_cropped


#show image
if image_size_settings == 1:
    if use_original_margins:
        plt.imshow(convert_channels_RGBA(image))
    else:
        plt.imshow(crop_image(original_width, original_height, image_length, image_height, convert_channels_RGBA(image)))
    plt.axis('off') # Hide the axes
    plt.show()

elif image_size_settings == 0:
    # Directory to save the processed images
    preprocessed_dir = './preprocessed_images_drone_images'
    if not os.path.exists(preprocessed_dir):
        os.makedirs(preprocessed_dir)


    for key, image_path in image_dict.items():
        original_image = Image.open(image_path)
        modified_image = crop_image(original_width, original_height, image_length, image_height, convert_channels_RGBA(original_image))
        # Define the save path for the modified image
        save_path = os.path.join(preprocessed_dir, f'{key}_1024x1024.png')
        # Save the modified image
        modified_image.save(save_path)
        print(f'Saved modified image to: {save_path}')

else:
    raise ValueError("Invalid input. Please provide a 1 or 0 at the end of argument.")

