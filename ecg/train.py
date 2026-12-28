from pathlib import Path
import argparse
import json
import tensorflow as tf

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)
    loader = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    train = loader.flow_from_directory(args.train, target_size=(224,224), batch_size=16, shuffle=True, seed=42)
    labels = sorted(train.class_indices, key=train.class_indices.get)
    valid = loader.flow_from_directory(args.validation, classes=labels, target_size=(224,224), batch_size=16, shuffle=False)
    base = tf.keras.applications.MobileNetV2(input_shape=(224,224,3), include_top=False, weights="imagenet")
    base.trainable = False
    inputs = tf.keras.Input((224,224,3))
    x = tf.keras.layers.Rescaling(2., offset=-1.)(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = tf.keras.layers.Dense(len(labels), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train, validation_data=valid, epochs=args.epochs)
    Path("artifacts").mkdir(exist_ok=True)
    model.save("artifacts/ecg.keras")
    Path("artifacts/labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
