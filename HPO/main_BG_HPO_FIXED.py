#!/usr/bin/env python
# coding: utf-8

# In[1]:


# =========================================================
# Imports
# =========================================================
import os, math, random
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# In[4]:


# =========================================================
# Configuration
# =========================================================
IMG_SIZE = (256, 256)
BATCH_SIZE = 32
DATASET_DIR = "../Glaucoma-datasets/combined/preprocessed_bengraham"
EPOCHS = 20
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 752817
AUTOTUNE = tf.data.AUTOTUNE

tf.random.set_seed(SEED)
np.random.seed(SEED)


# In[5]:


# =========================================================
# Dataset Loading & Split
# =========================================================
def make_splits(dataset_dir):
    full_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        label_mode='binary',
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED
    )
    n = full_ds.cardinality().numpy()
    n_train = int(math.floor(n * (1 - VAL_RATIO - TEST_RATIO)))
    n_val   = int(math.floor(n * VAL_RATIO))
    n_test  = n - n_train - n_val
    train_ds = full_ds.take(n_train)
    val_ds   = full_ds.skip(n_train).take(n_val)
    test_ds  = full_ds.skip(n_train + n_val)
    print(f"Dataset batches: train={n_train}, val={n_val}, test={n_test}")
    return train_ds, val_ds, test_ds, full_ds.class_names

def add_preprocess(ds, augment=False):
    def preprocess(x, y):
        x = tf.cast(x, tf.float32)
        return x, y
    ds = ds.map(preprocess, num_parallel_calls=AUTOTUNE)
    if augment:
        aug = tf.keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
            layers.RandomBrightness(0.1),
        ])
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)
    return ds.cache().prefetch(AUTOTUNE)

train_raw, val_raw, test_raw, class_names = make_splits(DATASET_DIR)
train_ds = add_preprocess(train_raw, augment=True)
val_ds   = add_preprocess(val_raw)
test_ds  = add_preprocess(test_raw)
POS_CLASS = class_names.index("Glaucoma")
print("Positive class index:", POS_CLASS)


# In[ ]:


# =========================================================
# Class Weights
# =========================================================
def get_all_labels(ds):
    labs = []
    for _, y in ds.unbatch():
        labs.append(int(y.numpy()))
    return np.array(labs)

y_train_all = get_all_labels(train_raw)
classes = np.array([0,1], dtype=int)
weights = compute_class_weight('balanced', classes=classes, y=y_train_all)
class_weights = {i: w for i,w in zip(classes, weights)}
print("Class weights:", class_weights)


# In[ ]:


# =========================================================
# Build Model (Fixed from HPO)
# =========================================================
def build_fixed_model():
    base = EfficientNetB0(include_top=False, input_shape=IMG_SIZE+(3,), weights='imagenet')
    base.trainable = False

    inp = layers.Input(IMG_SIZE+(3,))
    x = tf.keras.applications.efficientnet.preprocess_input(inp)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(448, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(256, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc")]
    )
    return model

model = build_fixed_model()
model.summary()


# In[ ]:


# =========================================================
# Stage 1: Train Head Only
# =========================================================
ckpt_path = "compare_BG/best_cnn_proposed_fixedHPO.keras"
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(ckpt_path, monitor="val_auc", mode="max", save_best_only=True),
    tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=4, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=2, min_lr=1e-6)
]

print("\n===== Stage 1: Training Dense Head =====")
history1 = model.fit(train_ds, validation_data=val_ds,
                     epochs=EPOCHS, class_weight=class_weights, callbacks=callbacks)


# In[ ]:


# =========================================================
# Stage 2: Fine-Tune deeper EfficientNet
# =========================================================
print("\n===== Stage 2: Fine-tuning EfficientNet (unfreeze deeper layers) =====")
base = model.layers[1]  # EfficientNet backbone
base.trainable = True
for layer in base.layers[:-60]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="binary_crossentropy",
    metrics=[tf.keras.metrics.AUC(name="auc")]
)

history2 = model.fit(train_ds, validation_data=val_ds,
                     epochs=10, class_weight=class_weights, callbacks=callbacks)

best_model = tf.keras.models.load_model(ckpt_path, compile=False)


# In[ ]:


# =========================================================
# Evaluation utilities
# =========================================================
def collect_probs(ds, model):
    y_true, y_pred = [], []
    for x, y in ds:
        p = model.predict(x, verbose=0).ravel()
        y_true.extend(y.numpy().astype(int).tolist())
        y_pred.extend(p.tolist())
    return np.array(y_true), np.array(y_pred)

def evaluate_model(model, name="cnn_proposed_fixedHPO"):
    y_true, y_pred = collect_probs(test_ds, model)
    if POS_CLASS == 0:
        p_gl = 1.0 - y_pred
        y_bin = (y_true == 0).astype(int)
    else:
        p_gl = y_pred
        y_bin = (y_true == 1).astype(int)

    # Adaptive threshold via ROC
    fpr, tpr, thr = roc_curve(y_bin, p_gl)
    opt_idx = np.argmax(tpr - fpr)
    best_thr = thr[opt_idx]
    print(f"\nOptimal threshold = {best_thr:.3f}")

    y_hat = (p_gl >= best_thr).astype(int)
    acc = accuracy_score(y_bin, y_hat)
    f1 = f1_score(y_bin, y_hat)
    auc = roc_auc_score(y_bin, p_gl)
    cm = confusion_matrix(y_bin, y_hat)
    print(f"[{name}] Accuracy={acc:.3f} | F1={f1:.3f} | AUC={auc:.3f}")
    print("Confusion matrix:\n", cm)

    # Pastikan array 1D
    y_bin = np.array(y_bin).ravel()
    p_gl = np.array(p_gl).ravel()

    # Plot ROC
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f"AUC={auc:.3f}")
    plt.plot([0,1],[0,1],'--',color='gray')
    plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.title(f"ROC Curve — {name}")
    plt.legend(); plt.grid(True); plt.show()

    # Plot probability distribution
    sns.histplot(p_gl[y_bin == 1], color='red', label='Glaucoma', kde=True, bins=20, common_norm=False)
    sns.histplot(p_gl[y_bin == 0], color='blue', label='Non-Glaucoma', kde=True, bins=20, common_norm=False)
    plt.legend(); plt.title("Predicted probability distribution"); plt.show()

    return acc, f1, auc, best_thr


# In[ ]:


# =========================================================
# Run Evaluation
# =========================================================
evaluate_model(best_model)

