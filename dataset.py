import os
import csv
import cv2
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset
from string import ascii_lowercase
from utils import read_csv


class SignLangDataset(Dataset):
    """Sign language dataset"""

    def __init__(self, csv_file=None, root_dir=None, class_index_map=None, transform=None, preprocessed_data=None):
        """
        Args:
            csv_file (string, optional): Path to the csv file with annotations.
            root_dir (string, optional): Directory with all the images.
            class_index_map (dict, optional): Optional class name to index map.
            transform (callable, optional): Optional transform to be applied on a sample.
            preprocessed_data (list of dict, optional): Preprocessed data with keys 'image' and 'label'.
        """
        self.transform = transform
        # List of class names in order
        self.class_names = list(map(str, list(range(10)))) + list(ascii_lowercase)

        if preprocessed_data is not None:
            # Case: Dataset is already preprocessed
            self.data = preprocessed_data
            self.preloaded = True
        else:
            # Case: Load raw images from CSV and root_dir
            self.data = read_csv(os.path.join(root_dir, csv_file))
            self.root_dir = root_dir
            self.class_index_map = class_index_map
            self.preloaded = False

    def __len__(self):
        """
        Calculates the length of the dataset-
        """
        return len(self.data)

    def __getitem__(self, idx):
        """
        Returns one sample (dict consisting of an image and its label)
        """
        if torch.is_tensor(idx):
            idx = idx.tolist()

        if self.preloaded:
            return self.data[idx]  # already {'image': ..., 'label': ...}
        
        # Otherwise, read and process raw image from file
        image_path = os.path.join(self.root_dir, self.data[idx][1])
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        # Shape of the image should be H,W,C where C=1
        image = np.expand_dims(image, 0)
        # The label is the index of the class name in the list ['0','1',...,'9','a','b',...'z']
        # because we should have integer labels in the range 0-35 (for 36 classes)
        label = self.class_names.index(self.data[idx][0])
                
        sample = {'image': image, 'label': label}

        #if self.transform:
        #    sample = self.transform(sample)

        return sample