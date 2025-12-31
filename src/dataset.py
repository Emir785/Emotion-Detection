import tensorflow as tf
import numpy as np
from tensorflow.keras.applications.efficientnet import preprocess_input

# =========================
# MixUp (aynı kalıyor)
# =========================
def mixup_data(x, y, alpha=0.2):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.shape[0]
    index = np.random.permutation(batch_size)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


# =========================
# CutMix (aynı kalıyor)
# =========================
def cutmix_data(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha)

    batch_size, H, W, C = x.shape
    index = np.random.permutation(batch_size)

    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    x1 = np.clip(cx - cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y2 = np.clip(cy + cut_h // 2, 0, H)

    x_mixed = x.copy()
    x_mixed[:, y1:y2, x1:x2, :] = x[index, y1:y2, x1:x2, :]

    lam = 1 - ((x2 - x1) * (y2 - y1) / (W * H))
    return x_mixed, y, y[index], lam


# =========================
# 🚀 HIZLI DATASET LOADER
# =========================
def load_datasets(train_dir, test_dir, batch_size=32, img_size=(160, 160)):

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=True
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=False
    )

    # 🔴 class_names'i HEMEN AL
    class_names = train_ds.class_names

    # preprocess
    train_ds = train_ds.map(
        lambda x, y: (preprocess_input(x), y),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    val_ds = val_ds.map(
        lambda x, y: (preprocess_input(x), y),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    # cache + prefetch
    train_ds = train_ds.cache().prefetch(tf.data.AUTOTUNE)
    val_ds   = val_ds.cache().prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, class_names














