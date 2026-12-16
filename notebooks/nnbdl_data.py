"""Shared Fashion-MNIST split for Keras and PyTorch."""
from pathlib import Path
import numpy as np

SEED = 42
CACHE = Path("../data/fmnist_split.npz")    # notebooks folder
KEYS = ["X_tr", "X_va", "X_te", "y_tr", "y_va", "y_te"]
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress",
               "Coat", "Sandal", "Shirt", "Sneaker", "Bag",
               "Ankle boot"]

def load_split():
    if CACHE.exists():                  # fast path, no Keras
        data = np.load(CACHE)
        return tuple(data[k] for k in KEYS)
    from keras.datasets import fashion_mnist
    from sklearn.model_selection import train_test_split
    (X, y), (X_te, y_te) = fashion_mnist.load_data()
    X = (X.reshape(-1, 784) / 255.0).astype("float32")
    X_te = (X_te.reshape(-1, 784) / 255.0).astype("float32")
    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=10_000, random_state=SEED, stratify=y)
    split = (X_tr, X_va, X_te, y_tr, y_va, y_te)
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, **dict(zip(KEYS, split)))
    return split
