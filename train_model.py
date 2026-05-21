import os
import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Rescaling, RandomFlip, RandomRotation, Conv2D, MaxPooling2D, BatchNormalization, Flatten
from tensorflow.keras.models import Sequential, Model
import numpy as np
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# Configuration
DATASET_DIR = r"c:\Users\moham\OneDrive\Desktop\cardio (3)\cardio-23.1.pythonflask\main dataset\dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 100
MODEL_SAVE_PATH = "cardio_model.h5"

def prepare_datasets():
    print("Loading datasets...")
    # Load training data
    train_ds = image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='categorical'
    )

    # Load validation data
    val_ds = image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='categorical'
    )

    class_names = train_ds.class_names
    print(f"Found {len(class_names)} classes: {class_names}")

    # Optimize performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, class_names

def build_model(num_classes):
    print("Building Custom CNN for Retinal Scan Analysis...")
    
    model = Sequential([
        # 1. Input & Augmentation
        tf.keras.Input(shape=IMG_SIZE + (3,)),
        RandomFlip("horizontal_and_vertical"),
        RandomRotation(0.2),
        Rescaling(1./255), # Standard normalization for Custom CNNs (0-1)

        # 2. Convolution Block 1
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        # 3. Convolution Block 2
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        # 4. Convolution Block 3
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        # 5. Convolution Block 4
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        # 6. Classification Head
        GlobalAveragePooling2D(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])

    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=0.001), 
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

def main():
    # 1. Prepare data
    try:
        train_ds, val_ds, class_names = prepare_datasets()
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    num_classes = len(class_names)
    model = build_model(num_classes)

    # Compute class weights because datasets like this are usually heavily imbalanced
    # (e.g., 300 healthy vs 30 heart attack), causing the model to just guess "Healthy"
    # to artificially get a high accuracy score.
    total = sum([len(os.listdir(os.path.join(DATASET_DIR, d))) for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))])
    class_weights = {}
    for i, class_name in enumerate(class_names):
        try:
            count = len(os.listdir(os.path.join(DATASET_DIR, class_name)))
            # Standard class weighting formula
            weight = (1 / count) * (total / num_classes)
            class_weights[i] = weight
            print(f"Class '{class_name}' ({count} images) -> weight: {weight:.2f}")
        except FileNotFoundError:
            class_weights[i] = 1.0

    # 3. Setup callbacks
    checkpoint = ModelCheckpoint(
        MODEL_SAVE_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=25, # Give the model more time to find a way out of local minima
        restore_best_weights=True
    )

    # 4. Train the model
    print(f"Starting training for {EPOCHS} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[checkpoint, early_stop],
        class_weight=class_weights
    )

    # 5. Save the final un-optimized model (the checkpoint will save the best one automatically)
    print(f"Training complete. Best model saved as '{MODEL_SAVE_PATH}'.")
    
    # Optional: Save class names so the app knows how to map predictions
    import json
    with open('class_names.json', 'w') as f:
        json.dump(class_names, f)

if __name__ == "__main__":
    # Prevent TF from eating all GPU memory if one exists
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
            
    main()
