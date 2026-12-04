"""CNN-BiGRU-attention binary classifier built with TensorFlow/Keras."""

from tensorflow import keras


def build_classifier(
    feature_count: int,
    filters: int = 32,
    gru_units: int = 32,
    dropout: float = 0.25,
    learning_rate: float = 0.001,
) -> keras.Model:
    """Build the model for one flow represented as a feature sequence."""
    inputs = keras.Input(shape=(feature_count, 1), name="traffic_features")
    x = keras.layers.Conv1D(
        filters=filters,
        kernel_size=3,
        padding="same",
        activation="relu",
        name="cnn_feature_extractor",
    )(inputs)
    sequence = keras.layers.Bidirectional(
        keras.layers.GRU(
            gru_units,
            return_sequences=True,
            dropout=dropout,
        ),
        name="bigru",
    )(x)
    attended = keras.layers.Attention(name="attention")([sequence, sequence])
    x = keras.layers.GlobalAveragePooling1D(name="sequence_pooling")(attended)
    x = keras.layers.Dropout(dropout, name="classifier_dropout")(x)
    outputs = keras.layers.Dense(
        1,
        activation="sigmoid",
        name="normal_or_anomaly",
    )(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="enhanced_ids")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model
