from sklearn.decomposition import PCA
import numpy as np


def flatten_images(data):
    """
    Flattens a dataset of preprocessed images into a 2D feature matrix suitable for machine learning models.

    Args:
        data (torch.utils.data.Dataset): Dataset with samples like {'image': np.ndarray, 'label': int}

    Returns:
        Tuple[np.ndarray, np.ndarray]: X (features), y (labels)
    """
    flat_images = []
    labels = []
    for sample in data:
        img = sample['image']  # shape: (1, H, W)
        flat = img.flatten()
        flat_images.append(flat)
        labels.append(sample['label'])
    return np.array(flat_images), np.array(labels)


def apply_pca(images_flatten, n_components=100):
    """
    Applies PCA to a dataset of flattened images.

    Args:
        images_flatten (np.ndarray): Shape (num_samples, num_features)
        n_components (int): Number of principal components to keep

    Returns:
        reduced_images (np.ndarray): PCA-transformed data
        pca_model (PCA): Trained PCA model (optional for inverse_transform or later use)
    """
    pca = PCA(n_components=n_components)
    reduced_images = pca.fit_transform(images_flatten)
    return reduced_images, pca



# maybe also test Singular value decomposition