import cv2
import numpy as np
from tqdm import tqdm # Progress bar for preprocessing
from dataset import SignLangDataset
from dimensionality_reduction import flatten_images

def preprocess_image(image, border_size=10):
    if image.ndim == 3 and 1 in image.shape:
        image = np.squeeze(image)

    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)

    # calculate the mean of the background, by taking the border pixels
    top = image[:border_size, :]
    bottom = image[-border_size:, :]
    left = image[:, :border_size]
    right = image[:, -border_size:]

    border_pixels = np.concatenate([top.flatten(), bottom.flatten(), left.flatten(), right.flatten()])
    bg_mean = np.mean(border_pixels)
    
    # invert the image if the background is light
    if bg_mean > 127:
        image = 255 - image
        bg_mean = 255 - bg_mean  # update bg_mean after inversion

    image = image.astype(np.int16)
    image = image - int(bg_mean)
    image = np.clip(image, 0, 255).astype(np.uint8)

    # blur the image to reduce noise
    image = cv2.medianBlur(image, 5)

    # normalize the image
    image = image.astype(np.float32) / 255.0

    return np.expand_dims(image, 0)



def preprocess_dataset(dataset):
    preprocessed_data = []
    counter = 0
    for sample in tqdm(dataset, desc="Preprocessing dataset"): # Using tqdm for progress bar
        counter += 1
        image = sample['image']
        label = sample['label']
        
        preprocessed_image = preprocess_image(image)
        preprocessed_data.append({'image': preprocessed_image, 'label': label})
    
    return SignLangDataset(preprocessed_data=preprocessed_data)


if __name__ == "__main__":
    # preprocess the data, and save it in a npz-file
    dataset = SignLangDataset(csv_file="labels.csv", root_dir="sign_lang_train")
    preprocessed_dataset = preprocess_dataset(dataset)

    X, y = flatten_images(preprocessed_dataset)
    np.savez_compressed("preprocessed_data.npz", X=X, y=y)