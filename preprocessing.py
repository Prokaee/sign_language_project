from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
import cv2
import os
from tqdm import tqdm # Progress bar for preprocessing
from dataset import SignLangDataset


class ImagePreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, border_size=10):
        self.border_size = border_size

    def preprocess_image(self, image):

        if image.ndim == 3 and 1 in image.shape:
            image = np.squeeze(image)

        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)

        # calculate the mean of the background, by taking the border pixels
        top = image[:self.border_size, :]
        bottom = image[-self.border_size:, :]
        left = image[:, :self.border_size]
        right = image[:, -self.border_size:]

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


    def fit(self, X, y=None): # the Preprocessor does not learn from the data. Thus the fit-function is trivial
        return self

    def transform(self, X, y=None): # but the data gets transformed.
        return np.array([self.preprocess_image(x) for x in tqdm(X, desc="Preprocessing images")])


class ImageFlattener(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        # X shape: (n_samples, 1, 128, 128)
        return X.reshape((X.shape[0], -1))



def load_raw_data(
    csv_file="labels.csv", 
    root_dir="sign_lang_train", 
    save_path="raw_data.npz",
    save=False
):
    if os.path.exists(save_path):
        print(f"Found '{save_path}'. Loading raw data...")
        npz = np.load(save_path)
        X = npz["X"]
        y = npz["y"]
        return X, y
    
    # else: load the images
    print("raw_data file not found. Loading the data...")

    dataset = SignLangDataset(csv_file=csv_file, root_dir=root_dir)
    X = []
    y = []
    for sample in tqdm(dataset, desc="Loading images and labels"):
        X.append(sample["image"])
        y.append(sample["label"])

    if save:
        print(f"Saving data to '{save_path}'...")
        np.savez_compressed(save_path, X=X, y=y)
    
    print("Done.")
    return X, y
    

def load_or_preprocess_data(
    csv_file="labels.csv", 
    root_dir="sign_lang_train", 
    save_path="preprocessed_data.npz",
    save=False
):
    if os.path.exists(save_path):
        print(f"Found '{save_path}'. Loading preprocessed data...")
        npz = np.load(save_path)
        X = npz["X"]
        y = npz["y"]
        return X, y

    # else: preprocess
    print("Preprocessed file not found. Loading and preprocessing data...")

    dataset = SignLangDataset(csv_file=csv_file, root_dir=root_dir)
    X = []
    y = []
    for sample in tqdm(dataset, desc="Loading images and labels"):
        X.append(sample["image"])
        y.append(sample["label"])

    print("Applying preprocessing...")
    preprocessor = ImagePreprocessor()
    X_processed = preprocessor.fit_transform(X)

    if save:
        print(f"Saving preprocessed data to '{save_path}'...")
        np.savez_compressed(save_path, X=X_processed, y=y)
        print("Done.")

    return X_processed, y
