# import tensorflow as tf
# import keras
import json
from keras.preprocessing.image import load_img, img_to_array # type: ignore
# from PIL import Image, ImageOps
from tensorflow.keras import layers, models # type: ignore
import os
# import sys
import re
import numpy as np # type: ignore
import cv2 # type: ignore
from sklearn.model_selection import train_test_split # type: ignore
import pandas as pd  # type: ignore
from matplotlib import pyplot as plt # type: ignore
from keras.utils import Sequence # type: ignore
from keras.optimizers import Adam, SGD # type: ignore

# Disable GPU usage if applicable
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# Disable MKL optimization if applicable
os.environ['TF_DISABLE_MKL'] = '1'

# Force CPU computation with specific optimization if applicable
os.environ["TF_CPU_COMPUTE"] = "1"

# change these depending on the computer
preprocessed_images_file = "/home/kommod/unet/Organized_Unet/preprocessed_images.txt"
mask_folder = "/home/kommod/unet/Organized_Unet/masked_images"

def create_mask_from_json(json_path, image_size):
    """Create binary mask from a JSON annotation file"""
    with open(json_path, 'r') as file:
        data = json.load(file)

    mask = np.zeros((image_size[1], image_size[0]), dtype=np.uint8)  # Start with empty mask

    for shape in data["shapes"]:
        points = np.array(shape["points"], dtype=np.int32)  # Convert polygon to NumPy array
        points = points.reshape((-1, 1, 2))
        cv2.fillPoly(mask, pts=[points], color=(255, 255, 255))  # Fill the polygon with white (255)

    return mask / 255.0  # Normalize to [0, 1]


def process_images_into_dic(preprocessed_images_file):
    preprocessed_images = {}
    with open(preprocessed_images_file, 'r') as f:
        for line in f:
            line = line.rstrip('\n')
            line = re.sub(r'\\', '/', line)
            line = re.sub('\"', '', line)
            if re.search("1024", line):
                str_num = re.findall(r"\d+_", line)[0]
                str_num = re.sub(r'\D', '', str_num)
                int_num = int(str_num)
                preprocessed_images[int_num] = line
    return preprocessed_images

image_dic = process_images_into_dic(preprocessed_images_file)

def load_images(image_dict, image_size=(1024, 1024)):
    images = []
    masks = []



    for image_id, image_path in image_dict.items():
        img = load_img(image_path, target_size=image_size)
        img_array = img_to_array(img) / 255.0 #normalize pixel values between 0 and 1
        images.append(img_array)

        # Construct mask path
        mask_path = os.path.join(mask_folder, f"{image_id}_1024x1024_masked.json")

        if os.path.exists(mask_path):
            mask_array = create_mask_from_json(mask_path, image_size)
            masks.append(mask_array)
            # plt.imshow(mask_array)  # Display the color mask
            # plt.show()
        else:
            print(f"Mask not found for {image_id}")
            masks.append(np.zeros((image_size[1], image_size[0]), dtype=np.float32))  # Empty mask if missing

    # return np.array(images), np.array(masks)
    ## For less memory usage
    return np.array(images, dtype=np.float32), np.array(masks, dtype=np.float32)




def unet_model(input_size=(1024, 1024, 3)):
    inputs = layers.Input(shape=input_size)

    # Downsampling
    conv1 = layers.Conv2D(64, 3, activation='relu', padding='same')(inputs)
    conv1 = layers.Conv2D(64, 3, activation='relu', padding='same')(conv1)
    pool1 = layers.MaxPooling2D(pool_size=(2, 2))(conv1)  # 1024 → 512

    conv2 = layers.Conv2D(128, 3, activation='relu', padding='same')(pool1)
    conv2 = layers.Conv2D(128, 3, activation='relu', padding='same')(conv2)
    pool2 = layers.MaxPooling2D(pool_size=(2, 2))(conv2)  # 512 → 256

    conv3 = layers.Conv2D(256, 3, activation='relu', padding='same')(pool2)
    conv3 = layers.Conv2D(256, 3, activation='relu', padding='same')(conv3)
    pool3 = layers.MaxPooling2D(pool_size=(2, 2))(conv3)  # 256 → 128

    conv4 = layers.Conv2D(512, 3, activation='relu', padding='same')(pool3)
    conv4 = layers.Conv2D(512, 3, activation='relu', padding='same')(conv4)
    pool4 = layers.MaxPooling2D(pool_size=(2, 2))(conv4)  # 128 → 64

    # Bottleneck
    conv5 = layers.Conv2D(1024, 3, activation='relu', padding='same')(pool4)
    conv5 = layers.Conv2D(1024, 3, activation='relu', padding='same')(conv5)

    # Upsampling
    up1 = layers.UpSampling2D(size=(2, 2))(conv5)  # 64 → 128
    concat1 = layers.Concatenate()([up1, conv4])
    conv6 = layers.Conv2D(512, 3, activation='relu', padding='same')(concat1)
    conv6 = layers.Conv2D(512, 3, activation='relu', padding='same')(conv6)

    up2 = layers.UpSampling2D(size=(2, 2))(conv6)  # 128 → 256
    concat2 = layers.Concatenate()([up2, conv3])
    conv7 = layers.Conv2D(256, 3, activation='relu', padding='same')(concat2)
    conv7 = layers.Conv2D(256, 3, activation='relu', padding='same')(conv7)

    up3 = layers.UpSampling2D(size=(2, 2))(conv7)  # 256 → 512
    concat3 = layers.Concatenate()([up3, conv2])
    conv8 = layers.Conv2D(128, 3, activation='relu', padding='same')(concat3)
    conv8 = layers.Conv2D(128, 3, activation='relu', padding='same')(conv8)

    up4 = layers.UpSampling2D(size=(2, 2))(conv8)  # 512 → 1024
    concat4 = layers.Concatenate()([up4, conv1])
    conv9 = layers.Conv2D(64, 3, activation='relu', padding='same')(concat4)
    conv9 = layers.Conv2D(64, 3, activation='relu', padding='same')(conv9)

    outputs = layers.Conv2D(1, 1, activation='sigmoid')(conv9)

    model = models.Model(inputs=[inputs], outputs=[outputs])

    return model



model = unet_model(input_size=(1024,1024,3))

optimizer_choice = "Adam"

optimizer = Adam(learning_rate=0.0001) if optimizer_choice == "Adam" else SGD(learning_rate=0.001) #Use Adam for learning rate of 0.0001 and SGD for learning rate of 0.001


model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
b_size = 8

class ImageDataGenerator(Sequence):
    def __init__(self, image_dict, mask_folder, batch_size=b_size, image_size=(1024, 1024)):
        self.image_dict = image_dict
        self.mask_folder = mask_folder
        self.batch_size = batch_size
        self.image_size = image_size
        self.image_ids = list(image_dict.keys())

    def __len__(self):
        return int(np.floor(len(self.image_ids) / self.batch_size))

    def __getitem__(self, index):
        batch_ids = self.image_ids[index * self.batch_size:(index + 1) * self.batch_size]
        images = []
        masks = []
        for image_id in batch_ids:
            img = load_img(self.image_dict[image_id], target_size=self.image_size)
            img_array = img_to_array(img)  # normalize
            images.append(img_array)

            mask_path = os.path.join(self.mask_folder, f"{image_id}_1024x1024_masked.json")
            if os.path.exists(mask_path):
                mask_array = create_mask_from_json(mask_path, self.image_size)
            else:
                mask_array = np.zeros((self.image_size[1], self.image_size[0]), dtype=np.float32)
            masks.append(mask_array)

        return np.array(images, dtype=np.float32), np.array(masks, dtype=np.float32) / 255.0

epochs = 10


images, masks = load_images(image_dic)

X_train, X_test, y_train, y_test = train_test_split(images, masks, test_size=0.2,random_state=42)
image_ids = list(image_dic.keys())
train_ids, val_ids = train_test_split(image_ids, test_size=0.2, random_state = 42)

train_dict = {key: image_dic[key] for key in train_ids}
val_dict = {key: image_dic[key] for key in val_ids}

train_generator = ImageDataGenerator(train_dict, mask_folder, batch_size=b_size, image_size=(1024,1024))
val_generator = ImageDataGenerator(val_dict, mask_folder, batch_size=b_size, image_size=(1024,1024))


# Define path for batch log
batch_log_path = f"/home/kommod/unet/Organized_Unet/data_figures/batch_history_{epochs}_epochs_{optimizer_choice}.csv"

history = model.fit(
    train_generator, epochs=epochs, validation_data=val_generator, workers =4, use_multiprocessing=True
    )



history_df = pd.DataFrame(history.history)

history_df.to_csv('/home/kommod/unet/Organized_Unet/data_figures/history_' +  str(epochs) + '_epochs_' + optimizer_choice + '.csv', index=False)

plt.figure(figsize=(12,6))

# Plotting code for accuracy and loss
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()


# Save the figure
plt.savefig('/home/kommod/unet/Organized_Unet/data_figures/training_plot_' + str(epochs) + '_epochs_' + optimizer_choice + '.png')