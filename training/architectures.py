"""The two classifiers. Both end in one sigmoid unit that outputs P(pneumonia)."""

from __future__ import annotations

from tensorflow.keras import Input, Model, Sequential, layers, metrics, optimizers
from tensorflow.keras.applications import ResNet50

INPUT_SHAPE = (224, 224, 3)
FINE_TUNED_LAYERS = 20


def compile_model(model: Model, learning_rate: float) -> Model:
    model.compile(
        optimizer=optimizers.Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", metrics.Precision(name="precision"), metrics.Recall(name="recall")],
    )
    return model


def build_baseline() -> Model:
    """Four convolution blocks trained from scratch (6.66M parameters)."""
    stack = [Input(INPUT_SHAPE)]
    for index, filters in enumerate((32, 64, 128, 128)):
        # Grad-CAM looks up conv2d_3, so the names are fixed here.
        name = "conv2d" if index == 0 else f"conv2d_{index}"
        stack.append(layers.Conv2D(filters, 3, activation="relu", padding="same", name=name))
        stack.append(layers.MaxPooling2D())
    stack += [
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ]
    return compile_model(Sequential(stack), 1e-3)


def build_resnet(weights: str | None = "imagenet") -> tuple[Model, Model]:
    """Frozen ResNet50 with a new classification head. Returns (model, base)."""
    base = ResNet50(weights=weights, include_top=False, input_shape=INPUT_SHAPE, name="resnet50")
    base.trainable = False
    inputs = Input(INPUT_SHAPE)
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return compile_model(Model(inputs, outputs), 1e-4), base


def unfreeze_top(model: Model, base: Model) -> Model:
    """Make the last 20 ResNet50 layers trainable, with a lower learning rate."""
    base.trainable = True
    for layer in base.layers[:-FINE_TUNED_LAYERS]:
        layer.trainable = False
    return compile_model(model, 1e-5)
