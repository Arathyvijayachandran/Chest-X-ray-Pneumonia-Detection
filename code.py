import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import os

st.title("Chest X-ray Pneumonia Detection")

# --- CONFIG ---
BASE_DIR = "data_zips"  # your folder name containing train, val, test

train_path = os.path.join(BASE_DIR, "train")
val_path = os.path.join(BASE_DIR, "val")
test_path = os.path.join(BASE_DIR, "test")

# --- CHECK FOLDERS ---
if not (os.path.exists(train_path) and os.path.exists(val_path) and os.path.exists(test_path)):
    st.error(" Dataset folders not found! Please ensure data_zips/train, val, and test exist.")
    st.stop()
else:
    st.success(" Dataset folders found successfully!")

# --- DATA GENERATORS ---
train_datagen = ImageDataGenerator(rescale=1.0 / 255)
val_datagen = ImageDataGenerator(rescale=1.0 / 255)
test_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_generator = train_datagen.flow_from_directory(
    train_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary"
)

val_generator = val_datagen.flow_from_directory(
    val_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary"
)

test_generator = test_datagen.flow_from_directory(
    test_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary",
    shuffle=False
)

st.write(f" Train samples: {train_generator.samples}")
st.write(f" Validation samples: {val_generator.samples}")
st.write(f" Test samples: {test_generator.samples}")

# --- BUILD MODEL ---
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# --- TRAIN MODEL ---
st.info("Training model... (this may take a few minutes)")
history = model.fit(train_generator, validation_data=val_generator, epochs=5)
st.success(" Model training completed!")

# --- EVALUATE ---
test_loss, test_acc = model.evaluate(test_generator)
st.write(f" Test Accuracy: **{test_acc * 100:.2f}%**")

# --- PREDICT SINGLE IMAGE ---
st.subheader(" Predict your X-ray image")
img_file = st.file_uploader("Upload a chest X-ray image", type=["jpg", "jpeg", "png"])

if img_file:
    from tensorflow.keras.preprocessing import image
    import numpy as np

    img = image.load_img(img_file, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]
    if prediction > 0.5:
        st.error(f" Pneumonia Detected (Confidence: {prediction:.2f})")
    else:
        st.success(f" Normal (Confidence: {1 - prediction:.2f})")
