import csv
import dataset
import torch
from torch.utils.data import Subset
import random


def read_csv(csv_file):
    with open(csv_file, newline='') as f:
        reader = csv.reader(f)
        data = list(reader)
    return data


def split_dataset(dataset, split_ratio=0.8, shuffle=True, seed=42):
    """
    Splits a Dataset object into two subsets (train/val).

    Args:
        dataset (Dataset): The full dataset to split.
        split_ratio (float): Fraction of data to go into the first split.
        shuffle (bool): Whether to shuffle before splitting.
        seed (int): Random seed for reproducibility.

    Returns:
        (train_dataset, val_dataset): Two Subset objects.
    """
    length = len(dataset)
    indices = list(range(length))

    if shuffle:
        random.seed(seed)
        random.shuffle(indices)

    split = int(split_ratio * length)
    train_indices = indices[:split]
    val_indices = indices[split:]

    return Subset(dataset, train_indices), Subset(dataset, val_indices)