from PIL import Image
import re
import sys
"""
Instructions for terminal:
input
python .venv/write_image_info.py name_of_input_file name_of_output_file
"""

image_path = 'C:/Users/gibso/OneDrive/Desktop/Phragmites_research/Unet/images/20220713_150939.jpg'

# Initialize count outside the loop to avoid resetting each time
image_file_path = sys.argv[1]
image_output_path = sys.argv[2]
count = 0
images_str = ''
with open(image_file_path, 'r') as file:
    for line in file:
        line = line.rstrip('\n')
        line = re.sub(r'\\', '/', line)  # Replace backslashes with forward slashes
        line = re.sub(r'"', '', line)
        images_str += f'{line}\n'
with open(image_file_path, 'w') as file:
    file.write('')
with open(image_file_path, 'a') as file:
    for line in images_str:
        file.write(line)
with open(image_output_path, 'w') as file:
    file.write('Index\tImage_Path\tWidth/tHeight\tImages_Quality\n')

# Open 'Images_library' and process each image
with open(image_file_path, 'r') as library:
    for line in library:
        line = line.rstrip('\n')

        image_path = line
        try:
            image = Image.open(image_path)
            width, height = image.size
            description = 'High_quality_fragmites_image' if width > 1000 and height > 1000 else 'Low_quality_fragmites_image'

            # Increment count for each image
            count += 1

            # Append the image information to 'images.tsv'
            with open(image_output_path, 'a') as file:
                file.write(f'{count}\t{image_path}\t{width}\t{height}\t{description}\n')

        except FileNotFoundError:
            print(f'Error: The file {image_path} was not found.')
        except IOError:
            print(f'Error: The file {image_path} could not be opened as an image.')


