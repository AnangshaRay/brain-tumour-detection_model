# brain_tumor_model.py — cleaned and runnable

# --- system / data libs ---
import os
import itertools
import numpy as np
import pandas as pd
import seaborn as sns
sns.set_style('darkgrid')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

# --- Keras / TF ---
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adamax
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# --- misc ---
import warnings
warnings.filterwarnings('ignore')

print("Python:", sys := (lambda: None) or None)  # harmless placeholder to avoid linter noise
print("TensorFlow version:", tf.__version__)

# -------------------------
# PATHS (update if needed)
# -------------------------
train_data_dir = r"C:\Users\Anangsha\OneDrive\Documents\cv brain\Training"
test_data_dir  = r"C:\Users\Anangsha\OneDrive\Documents\cv brain\Testing"

# Quick existence checks
if not os.path.isdir(train_data_dir):
    raise FileNotFoundError(f"Training path not found: {train_data_dir}")
if not os.path.isdir(test_data_dir):
    raise FileNotFoundError(f"Testing path not found: {test_data_dir}")

# -------------------------
# Optional: build a dataframe of filepaths (used for quick class balance plot)
# -------------------------
def build_df_from_dir(base_dir):
    filepaths = []
    labels = []
    for class_name in os.listdir(base_dir):
        class_path = os.path.join(base_dir, class_name)
        if not os.path.isdir(class_path):
            continue
        for f in os.listdir(class_path):
            # skip hidden/system files that are not images
            if f.startswith('.'):
                continue
            filepaths.append(os.path.join(class_path, f))
            labels.append(class_name)
    return pd.DataFrame({'filepaths': filepaths, 'labels': labels})

train_df = build_df_from_dir(train_data_dir)
test_df = build_df_from_dir(test_data_dir)

print("Training samples:", len(train_df))
print("Testing samples:", len(test_df))
print("Classes:", train_df.labels.unique().tolist())

# Plot training class balance (pie)
data_balance = train_df.labels.value_counts()
def custom_autopct(pct):
    total = data_balance.sum()
    val = int(round(pct*total/100.0))
    return "{:.1f}%\n({:d})".format(pct, val)

plt.figure(figsize=(6,6))
plt.pie(data_balance, labels=data_balance.index, autopct=custom_autopct)
plt.title("Training data balance")
plt.axis("equal")
plt.show(block=False)
plt.pause(2)
plt.close()

# -------------------------
# Generators
# -------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# augmentation + validation split for training directory
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.15,
    shear_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

# train and validation generators from same Training folder
train_gen = train_datagen.flow_from_directory(
    train_data_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_gen = train_datagen.flow_from_directory(
    train_data_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=True
)

# test generator from Testing folder (no augmentation, only rescale)
test_datagen = ImageDataGenerator(rescale=1./255)
test_gen = test_datagen.flow_from_directory(
    test_data_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# classes dictionary
g_dict = train_gen.class_indices
classes = list(g_dict.keys())
class_count = len(classes)
print("Found classes:", classes, "class_count =", class_count)

# -------------------------
# Show some sample images from train_gen (already rescaled to [0,1])
# -------------------------
images, labels = next(train_gen)
plt.figure(figsize=(10,10))
for i in range(16):
    plt.subplot(4,4,i+1)
    img = images[i]        # already between 0-1
    plt.imshow(img)
    idx = np.argmax(labels[i])
    plt.title(classes[idx])
    plt.axis('off')
plt.tight_layout()
plt.show(block=False)
plt.pause(2)
plt.close()

# -------------------------
# Helper: small CNN model builder
# -------------------------
def build_cnn(input_shape=(224,224,3), num_classes=4):
    m = Sequential([
        Conv2D(32, (3,3), padding='same', activation='relu', input_shape=input_shape),
        MaxPooling2D(),
        Conv2D(64, (3,3), padding='same', activation='relu'),
        MaxPooling2D(),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    return m

# -------------------------
# Training config
# -------------------------
EPOCHS = 5   # set low for testing, increase later (e.g., 20-30)
CHECKPOINT_DIR = os.path.abspath("Web App")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# common callbacks
earlystop = EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)

# -------------------------
# 1) Train CNN
# -------------------------
model = build_cnn(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), num_classes=class_count)
model.compile(optimizer=Adamax(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
print("\n--- Model 1 (CNN) summary ---")
model.summary()

checkpoint1 = ModelCheckpoint(os.path.join(CHECKPOINT_DIR, 'best_model_cnn.keras'),
                              monitor='val_loss', save_best_only=True, verbose=1)

print("\nTraining Model 1 (CNN)...")
history = model.fit(train_gen, epochs=EPOCHS, validation_data=val_gen, callbacks=[checkpoint1, earlystop], verbose=1)

# Evaluate
print("\nEvaluating Model 1 on test set...")
best_cnn = keras.models.load_model(os.path.join(CHECKPOINT_DIR, 'best_model_cnn.keras'))
test_score = best_cnn.evaluate(test_gen, verbose=1)
print("CNN Test loss:", test_score[0], "Test acc:", test_score[1])

# -------------------------
# 2) Simple MLP on flattened images (not recommended for images but kept from your script)
#    We'll build a small MLP that expects flattened input; to reuse flow_from_directory, we'll use input_shape via Flatten layer.
# -------------------------
model2 = Sequential([
    Flatten(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(class_count, activation='softmax')
])
model2.compile(optimizer=Adamax(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
print("\n--- Model 2 (MLP) summary ---")
model2.summary()

checkpoint2 = ModelCheckpoint(os.path.join(CHECKPOINT_DIR, 'best_model_mlp.keras'),
                              monitor='val_loss', save_best_only=True, verbose=1)

print("\nTraining Model 2 (MLP)...")
history2 = model2.fit(train_gen, epochs=EPOCHS, validation_data=val_gen, callbacks=[checkpoint2, earlystop], verbose=1)

print("\nEvaluating Model 2 on test set...")
best_mlp = keras.models.load_model(os.path.join(CHECKPOINT_DIR, 'best_model_mlp.keras'))
test_score2 = best_mlp.evaluate(test_gen, verbose=1)
print("MLP Test loss:", test_score2[0], "Test acc:", test_score2[1])

# -------------------------
# 3) Transfer learning: VGG16 base (frozen)
# -------------------------
vgg_base = keras.applications.VGG16(weights='imagenet', include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
vgg_base.trainable = False

model3 = Sequential([
    vgg_base,
    Flatten(),
    Dense(256, activation='relu'),
    Dense(class_count, activation='softmax')
])
model3.compile(optimizer=Adamax(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
print("\n--- Model 3 (VGG16 base) summary ---")
model3.summary()

checkpoint3 = ModelCheckpoint(os.path.join(CHECKPOINT_DIR, 'best_model_vgg.keras'),
                              monitor='val_loss', save_best_only=True, verbose=1)

print("\nTraining Model 3 (VGG16)...")
history3 = model3.fit(train_gen, epochs=EPOCHS, validation_data=val_gen, callbacks=[checkpoint3, earlystop], verbose=1)

print("\nEvaluating Model 3 on test set...")
best_vgg = keras.models.load_model(os.path.join(CHECKPOINT_DIR, 'best_model_vgg.keras'))
test_score3 = best_vgg.evaluate(test_gen, verbose=1)
print("VGG Test loss:", test_score3[0], "Test acc:", test_score3[1])

# -------------------------
# Predictions + Confusion Matrix for best CNN (as example)
# -------------------------
print("\nPredicting on test set (CNN)...")
preds = best_cnn.predict(test_gen, verbose=1)
y_pred = np.argmax(preds, axis=1)
y_true = test_gen.classes

print("\nClassification Report (CNN):")
print(classification_report(y_true, y_pred, target_names=classes))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,8))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix (CNN)')
plt.colorbar()
tick_marks = np.arange(len(classes))
plt.xticks(tick_marks, classes, rotation=45)
plt.yticks(tick_marks, classes)
thresh = cm.max() / 2.
for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
    plt.text(j, i, cm[i, j], horizontalalignment='center', color='white' if cm[i, j] > thresh else 'black')
plt.tight_layout()
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.show()
