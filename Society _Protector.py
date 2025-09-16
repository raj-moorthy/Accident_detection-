import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam


dataset_dir = r"C:/Users/rajre/OneDrive/Documents/PROJECTS/Anamoly_Detection/data/train"

img_size = (224, 224)
batch_size = 16

train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_flow = train_datagen.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    subset="training"
)

valid_flow = train_datagen.flow_from_directory(
    dataset_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    subset="validation"
)


base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224,224,3))
x = GlobalAveragePooling2D()(base_model.output)
x = Dense(128, activation="relu")(x)
preds = Dense(len(train_flow.class_indices), activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=preds)

# Freeze base model layers (transfer learning)
for layer in base_model.layers:
    layer.trainable = False  

model.compile(optimizer=Adam(1e-4), loss="categorical_crossentropy", metrics=["accuracy"])

history = model.fit(
    train_flow,
    validation_data=valid_flow,
    epochs=50
)


model.save("accident_detection_model.h5")
print("✅ Model training complete & saved!")
