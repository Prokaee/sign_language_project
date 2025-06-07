from dataset import SignLangDataset
from preprocessing import preprocess_dataset, preprocess_image
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np


dataset = SignLangDataset(csv_file="labels.csv", root_dir="sign_lang_train")
#dataloader = DataLoader(dataset, batch_size=64, shuffle=True)


preprocessed_dataset = preprocess_dataset(dataset)

"""
for i in range(5):

    original = dataset[104+i]["image"].squeeze()
    processed = preprocess_image(original).squeeze()
    #processed = preprocessed_dataset[i]["image"].squeeze()


    plt.subplot(1, 2, 1)
    plt.imshow(original, cmap="gray")
    plt.title("Original")

    plt.subplot(1, 2, 2)
    plt.imshow(processed, cmap="gray")
    plt.title("Preprocessed")

    plt.show()"""