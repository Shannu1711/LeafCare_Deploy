"""Model creation and shared preprocessing for training and inference."""
import tensorflow as tf
from tensorflow.keras import layers

MODELS = ("cnn", "efficientnet_b0", "resnet50")
IMAGE_SIZE = 224


def preprocess_pixels(pixels, model_type):
    # Inputs are RGB float pixels in [0,255]. Match each backbone's training convention.
    if model_type == "resnet50":
        return tf.keras.applications.resnet50.preprocess_input(pixels)
    if model_type == "cnn":
        return pixels / 255.0
    if model_type == "efficientnet_b0":
        return pixels  # EfficientNetB0 contains its own input rescaling.
    raise ValueError(f"Unknown model: {model_type}")


def build_model(model_type, num_classes, learning_rate=1e-3, weights="imagenet"):
    inputs = tf.keras.Input((IMAGE_SIZE, IMAGE_SIZE, 3), name="leaf")
    base = None
    if model_type == "cnn":
        x = inputs
        for filters in (32, 64, 128):
            x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D()(x)
        x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    else:
        factory = {
            "efficientnet_b0": tf.keras.applications.EfficientNetB0,
            "resnet50": tf.keras.applications.ResNet50,
        }[model_type]
        base = factory(include_top=False, weights=weights, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
        base.trainable = False
        x = base(inputs, training=False)
    x = layers.Activation("linear", name="feature_map")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(.30)(x)
    logits = layers.Dense(num_classes, name="logits")(x)
    outputs = layers.Activation("softmax", name="predictions")(logits)
    model = tf.keras.Model(inputs, outputs, name=f"leafcare_{model_type}")
    compile_model(model, learning_rate)
    return model, base


def compile_model(model, learning_rate):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate), loss="categorical_crossentropy", metrics=["accuracy"])


def fine_tune(model, base, learning_rate):
    base.trainable = True
    for layer in base.layers:
        layer.trainable = False
    for layer in base.layers[-40:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True
    compile_model(model, learning_rate)


def gradcam(model, batch, class_index):
    """Class-specific activation map from the final spatial feature tensor."""
    probe = tf.keras.Model(model.inputs, [model.get_layer("feature_map").output, model.get_layer("logits").output])
    batch = tf.convert_to_tensor(batch, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(batch)
        features, logits = probe(batch, training=False)
        score = logits[:, class_index]
    grads = tape.gradient(score, features)
    if grads is None:
        raise RuntimeError("Grad-CAM gradients unavailable")
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    heat = tf.nn.relu(tf.reduce_sum(features * weights, axis=-1))[0]
    return tf.math.divide_no_nan(heat, tf.reduce_max(heat)).numpy()
