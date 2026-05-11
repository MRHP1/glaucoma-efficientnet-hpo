#!/usr/bin/env python
# coding: utf-8

# ## Imports

# In[1]:


import numpy as np
import cv2
import tensorflow as tf

print(np.__version__)
print(cv2.__version__)
print("TF built with CUDA:", tf.test.is_built_with_cuda())
print("GPUs:", tf.config.list_physical_devices('GPU'))


# In[2]:


import os, math, random, json
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import EfficientNetB0
from sklearn.metrics import roc_auc_score, roc_curve, classification_report, accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt


# ## Configuration

# In[3]:


IMG_SIZE = (256, 256)
BATCH_SIZE = 32
EPOCHS_WARMUP = 5
EPOCHS_FINETUNE = 15
DATASET_DIR = "Glaucoma-datasets/combined/preprocessed_bengraham"
SEED = 752817
AUTOTUNE = tf.data.AUTOTUNE
tf.random.set_seed(SEED)
np.random.seed(SEED)


# ## Load datasets

# In[4]:


# ---------------------------------------------------------
# Dataset loading and split
# ---------------------------------------------------------
VAL_RATIO  = 0.15
TEST_RATIO = 0.15
TRAIN_RATIO = 1.0 - VAL_RATIO - TEST_RATIO

def make_splits(dataset_dir, img_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=SEED):
    full_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        label_mode='binary',
        image_size=img_size,
        batch_size=batch_size,
        shuffle=True,
        seed=seed
    )
    class_names = full_ds.class_names
    n = full_ds.cardinality().numpy()
    n_train = int(math.floor(n * TRAIN_RATIO))
    n_val   = int(math.floor(n * VAL_RATIO))
    n_test  = n - n_train - n_val
    train_ds = full_ds.take(n_train)
    val_ds   = full_ds.skip(n_train).take(n_val)
    test_ds  = full_ds.skip(n_train + n_val)
    print(f"Class names: {class_names} | batches train/val/test = {n_train}/{n_val}/{n_test}")
    return train_ds, val_ds, test_ds, class_names

def add_preprocess(ds, augment=False):
    def preprocess_batch(x, y):
        x = tf.cast(x, tf.float32)  # keep as float32
        return x, y

    ds = ds.map(preprocess_batch, num_parallel_calls=AUTOTUNE)

    if augment:
        aug = tf.keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.1),
        ])
        ds = ds.map(lambda x,y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)

    return ds.cache().prefetch(AUTOTUNE)


train_raw, val_raw, test_raw, class_names = make_splits(DATASET_DIR)
train_ds = add_preprocess(train_raw, augment=True)
val_ds   = add_preprocess(val_raw)
test_ds  = add_preprocess(test_raw)
POS_CLASS = class_names.index("Glaucoma")
print("Positive class index =", POS_CLASS)


# In[5]:


# ---------------------------------------------------------
# Compute class weights
# ---------------------------------------------------------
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


# In[6]:


def build_vit_tiny(input_shape=IMG_SIZE+(3,), d_model=128, num_heads=4, num_blocks=6, mlp_dim=256, patch=16):
    inp = layers.Input(input_shape)
    x = inp / 255.0
    h, w = IMG_SIZE
    num_patches = (h // patch) * (w // patch)

    x = layers.Conv2D(d_model, kernel_size=patch, strides=patch, padding="valid")(x)
    x = layers.Reshape((num_patches, d_model))(x)
    x = layers.LayerNormalization()(x)

    cls_emb = layers.Embedding(1, d_model)(tf.zeros((tf.shape(x)[0], 1), dtype=tf.int32))
    pos_emb = layers.Embedding(num_patches + 1, d_model)(tf.range(start=0, limit=num_patches + 1, delta=1))
    x = tf.concat([cls_emb, x], axis=1)
    x = x + pos_emb
    x = layers.Dropout(0.1)(x)

    for _ in range(num_blocks):
        nx = layers.LayerNormalization()(x)
        attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model//num_heads)(nx, nx)
        x = layers.Add()([x, attn])
        nx = layers.LayerNormalization()(x)
        mlp = layers.Dense(mlp_dim, activation="gelu")(nx)
        mlp = layers.Dense(d_model)(mlp)
        x = layers.Add()([x, mlp])

    x = layers.LayerNormalization()(x)
    cls_token = layers.Lambda(lambda z: z[:, 0])(x)
    x = layers.Dropout(0.3)(cls_token)
    out = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inp, out)


# ## Build Model

# In[7]:


# ---------------------------------------------------------
# Model builder: cnn_basic / cnn_proposed / vit_tiny
# ---------------------------------------------------------
def build_model(kind):
    if kind == "cnn_basic":
        base = EfficientNetB0(include_top=False, input_shape=IMG_SIZE+(3,), weights='imagenet')
        base.trainable = False
        inp = layers.Input(IMG_SIZE+(3,))
        x = tf.keras.applications.efficientnet.preprocess_input(inp)
        x = base(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.4)(x)
        out = layers.Dense(1, activation="sigmoid")(x)
        model = models.Model(inp, out)
        ft_cut = -40
        return model, base, ft_cut

    if kind == "cnn_proposed":
        base = EfficientNetB0(include_top=False, input_shape=IMG_SIZE+(3,), weights='imagenet')
        base.trainable = False
        inp = layers.Input(IMG_SIZE+(3,))
        x = tf.keras.applications.efficientnet.preprocess_input(inp)
        x = base(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(128, activation="relu")(x)
        out = layers.Dense(1, activation="sigmoid")(x)
        model = models.Model(inp, out)
        ft_cut = -120
        return model, base, ft_cut

    if kind == "vit_tiny":
        model = build_vit_tiny()
        return model, None, None


# ## Helpers

# In[8]:


# ---------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------
def collect_probs(ds, model):
    y_true, y_pred = [], []
    for x, y in ds:
        p = model.predict(x, verbose=0).ravel()
        y_true.extend(y.numpy().astype(int).tolist())
        y_pred.extend(p.tolist())
    return np.array(y_true), np.array(y_pred)

def evaluate_model(model, kind):
    y_true, y_pred = collect_probs(test_ds, model)
    if POS_CLASS == 0:
        p_gl = 1.0 - y_pred
        y_bin = (y_true == 0).astype(int)
    else:
        p_gl = y_pred
        y_bin = (y_true == 1).astype(int)
    auc = roc_auc_score(y_bin, p_gl)
    y_hat = (p_gl >= 0.5).astype(int)
    acc = accuracy_score(y_bin, y_hat)
    f1 = f1_score(y_bin, y_hat, average="micro")
    print(f"\n[{kind}] Accuracy={acc:.3f}, Micro-F1={f1:.3f}, AUC={auc:.3f}")
    return {"model": kind, "accuracy": acc, "micro_f1": f1, "auc": auc}


# ## Train

# In[9]:


# =========================================================
# TRAIN: CNN Basic (EfficientNetB0)
# =========================================================
model, base, ft_cut = build_model("cnn_basic")
lr = 1e-3
model.compile(
    optimizer=tf.keras.optimizers.Adam(lr),
    loss="binary_crossentropy",
    metrics=[tf.keras.metrics.AUC(name="auc")]
)

ckpt = "compare_BG/best_cnn_basic.keras"
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_auc", mode="max", save_best_only=True),
    tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=5, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=2, min_lr=1e-6)
]

# Warm-up training (frozen EfficientNet)
history1 = model.fit(
    train_ds, validation_data=val_ds, epochs=EPOCHS_WARMUP,
    class_weight=class_weights, callbacks=callbacks
)

# Fine-tune top layers
base.trainable = True
for layer in base.layers[:ft_cut]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss="binary_crossentropy",
              metrics=[tf.keras.metrics.AUC(name="auc")])

history2 = model.fit(
    train_ds, validation_data=val_ds, epochs=EPOCHS_FINETUNE,
    class_weight=class_weights, callbacks=callbacks
)

best_cnn_basic = tf.keras.models.load_model(ckpt, compile=False)
result_cnn_basic = evaluate_model(best_cnn_basic, "cnn_basic")


# In[10]:


# =========================================================
# TRAIN: CNN Proposed (EfficientNetB0 + extra dense head)
# =========================================================
model, base, ft_cut = build_model("cnn_proposed")
lr = 1e-3
model.compile(
    optimizer=tf.keras.optimizers.Adam(lr),
    loss="binary_crossentropy",
    metrics=[tf.keras.metrics.AUC(name="auc")]
)

ckpt = "compare_BG/best_cnn_proposed.keras"
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_auc", mode="max", save_best_only=True),
    tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=5, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=2, min_lr=1e-6)
]

# Warm-up
history1 = model.fit(
    train_ds, validation_data=val_ds, epochs=EPOCHS_WARMUP,
    class_weight=class_weights, callbacks=callbacks
)

# Fine-tune deeper
base.trainable = True
for layer in base.layers[:ft_cut]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss="binary_crossentropy",
              metrics=[tf.keras.metrics.AUC(name="auc")])

history2 = model.fit(
    train_ds, validation_data=val_ds, epochs=EPOCHS_FINETUNE,
    class_weight=class_weights, callbacks=callbacks
)

best_cnn_proposed = tf.keras.models.load_model(ckpt, compile=False)
result_cnn_proposed = evaluate_model(best_cnn_proposed, "cnn_proposed")


# In[11]:


# =========================================================
# TRAIN: ViT Tiny
# =========================================================
model, base, ft_cut = build_model("vit_tiny")
lr = 3e-4
model.compile(
    optimizer=tf.keras.optimizers.Adam(lr),
    loss="binary_crossentropy",
    metrics=[tf.keras.metrics.AUC(name="auc")]
)

ckpt = "compare_BG/best_vit_tiny.keras"
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_auc", mode="max", save_best_only=True),
    tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=5, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=2, min_lr=1e-6)
]

# ViT trains end-to-end (no freeze/unfreeze)
history = model.fit(
    train_ds, validation_data=val_ds, epochs=EPOCHS_FINETUNE,
    class_weight=class_weights, callbacks=callbacks
)

best_vit_tiny = tf.keras.models.load_model(ckpt, compile=False)
result_vit_tiny = evaluate_model(best_vit_tiny, "vit_tiny")


# ## Evaluate

# In[12]:


# ---------------------------------------------------------
# Final Comprehensive Evaluation
# ---------------------------------------------------------
from sklearn.metrics import precision_score, recall_score, confusion_matrix, f1_score, roc_auc_score

def detailed_eval(model, kind):
    y_true, y_pred = collect_probs(test_ds, model)
    if POS_CLASS == 0:
        p_gl = 1.0 - y_pred
        y_bin = (y_true == 0).astype(int)
    else:
        p_gl = y_pred
        y_bin = (y_true == 1).astype(int)
    y_hat = (p_gl >= 0.5).astype(int)

    # Metrics
    acc = accuracy_score(y_bin, y_hat)
    f1_micro = f1_score(y_bin, y_hat, average="micro")
    f1_macro = f1_score(y_bin, y_hat, average="macro")
    f1_weighted = f1_score(y_bin, y_hat, average="weighted")
    prec = precision_score(y_bin, y_hat)
    rec = recall_score(y_bin, y_hat)
    auc = roc_auc_score(y_bin, p_gl)

    cm = confusion_matrix(y_bin, y_hat)
    tn, fp, fn, tp = cm.ravel()

    print(f"\n[{kind}]")
    print(f"Accuracy={acc:.3f} | AUC={auc:.3f} | Precision={prec:.3f} | Recall={rec:.3f}")
    print(f"F1: micro={f1_micro:.3f} | macro={f1_macro:.3f} | weighted={f1_weighted:.3f}")
    print(f"Confusion matrix:\n[[TN={tn}, FP={fp}], [FN={fn}, TP={tp}]]")

    return {
        "model": kind,
        "accuracy": acc,
        "auc": auc,
        "precision": prec,
        "recall": rec,
        "f1_micro": f1_micro,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp
    }

# Re-evaluate all saved models
results = [
    detailed_eval(best_cnn_basic, "cnn_basic"),
    detailed_eval(best_cnn_proposed, "cnn_proposed"),
    detailed_eval(best_vit_tiny, "vit_tiny"),
]

# ---------------------------------------------------------
# Nicely formatted summary
# ---------------------------------------------------------
print("\n========== FINAL COMPARISON (BG) ==========")
print(f"{'Model':<15} {'Acc':<7} {'AUC':<7} {'Prec':<7} {'Rec':<7} {'F1(macro)':<10} {'F1(weighted)':<13}")
print("-" * 70)
for r in results:
    print(f"{r['model']:<15} {r['accuracy']:<7.3f} {r['auc']:<7.3f} {r['precision']:<7.3f} "
          f"{r['recall']:<7.3f} {r['f1_macro']:<10.3f} {r['f1_weighted']:<13.3f}")

plt.figure(figsize=(6,5))
for r, m in zip(results, [best_cnn_basic, best_cnn_proposed, best_vit_tiny]):
    y_true, y_pred = collect_probs(test_ds, m)
    if POS_CLASS == 0:
        p_gl = 1.0 - y_pred
        y_bin = (y_true == 0).astype(int)
    else:
        p_gl = y_pred
        y_bin = (y_true == 1).astype(int)
    fpr, tpr, _ = roc_curve(y_bin, p_gl)
    plt.plot(fpr, tpr, label=f"{r['model']} (AUC={r['auc']:.3f})")

plt.plot([0,1],[0,1],'--',color='gray')
plt.xlabel("FPR"); plt.ylabel("TPR")
plt.title("ROC Curves — Glaucoma Positive")
plt.legend(); plt.grid(True)
plt.show()


# In[3]:


import tensorflow as tf
import numpy as np
import cv2
import os, random
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

# =========================
# Load Model
# =========================
MODEL_PATH = "compare_BG/best_cnn_proposed.keras"
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

IMG_SIZE = (256, 256)
# ⚠️ Your dataset assigns 'Glaucoma' = 0 and 'Non-Glaucoma' = 1
# So the model predicts probability for Non-Glaucoma (class 1)
# We'll convert it back so higher = Glaucoma
def load_image_for_model(img_bgr):
    """Resize and format image for model prediction (no preprocessing)."""
    img = cv2.resize(img_bgr, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = tf.cast(img, tf.float32)
    img = tf.expand_dims(img, 0)
    return img

# =========================
# Predict Folder — Random 10 (reproducible)
# =========================
def predict_fixed_10(folder_path, seed=123):
    folder = Path(folder_path)
    image_files = [p for p in folder.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif")]

    if not image_files:
        print("⚠️ No fundus images found in folder!")
        return None

    random.seed(seed)
    sample_files = random.sample(image_files, min(10, len(image_files)))

    results = []
    print(f"\n🔍 Predicting {len(sample_files)} random images from: {folder_path}\n")

    plt.figure(figsize=(12, 6))
    for i, img_fp in enumerate(sample_files, 1):
        img = cv2.imread(str(img_fp))
        if img is None:
            print(f"⚠️ Skipping unreadable file: {img_fp}")
            continue

        # Prepare image for model
        img_tensor = load_image_for_model(img)

        # Model outputs probability of Non-Glaucoma (class 1)
        prob_non_gl = model.predict(img_tensor, verbose=0)[0][0]
        prob_gl = 1.0 - prob_non_gl  # invert for Glaucoma probability
        label = "Glaucoma" if prob_gl >= 0.5 else "Non-Glaucoma"

        print(f"{img_fp.name:<30} → {label} (Glaucoma prob={prob_gl:.3f})")

        results.append({
            "filename": img_fp.name,
            "prob_glaucoma": float(prob_gl),
            "prediction": label
        })

        # Show small preview
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        plt.subplot(2, 5, i)
        plt.imshow(cv2.resize(img_rgb, (128, 128)))
        plt.title(f"{label}\n{prob_gl:.2f}", fontsize=9)
        plt.axis("off")

    plt.tight_layout()
    plt.show()

    return pd.DataFrame(results)

# =========================
# USAGE
# =========================
test_folder = r"Glaucoma-datasets/combined/test/drishti/preprocessed_bengraham/Glaucoma"
df_test_results = predict_fixed_10(test_folder, seed=32)

# Optional: save to CSV
# df_test_results.to_csv("predictions_preview.csv", index=False)

