import os
import shutil

#Dataset and loader
dataset_dir = "C:/Users/gibso/OneDrive/Desktop/Phragmites_research/rankingclassification/Captcha"


#make a flat folder
src_root = dataset_dir  # e.g., 'C:/.../rankingclassification/Captcha'
dst_root = 'flattened_dataset'    # New directory

class_names = ['0_not_phrag', '1_maybe_phrag', '2_phrag']

for class_name in class_names:
    os.makedirs(os.path.join(dst_root, class_name), exist_ok=True)

for image_folder in os.listdir(src_root):
    image_folder_path = os.path.join(src_root, image_folder)
    if not os.path.isdir(image_folder_path):
        continue

    for class_name in class_names:
        class_folder = os.path.join(image_folder_path, class_name)
        if not os.path.exists(class_folder):
            continue

        for fname in os.listdir(class_folder):
            src_file = os.path.join(class_folder, fname)
            dst_file = os.path.join(dst_root, class_name, f"{image_folder}_{fname}")
            shutil.copy2(src_file, dst_file)