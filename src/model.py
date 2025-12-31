from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
import tensorflow as tf

class FocalLoss(tf.keras.losses.Loss):
    """Focal Loss - zor örnekler üzerinde daha fazla odaklanır"""
    def __init__(self, alpha=1.0, gamma=2.0, label_smoothing=0.1, name="focal_loss"):
        super().__init__(name=name)
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
    
    def call(self, y_true, y_pred):
        # Label smoothing uygula
        num_classes = tf.shape(y_true)[-1]
        dtype = y_true.dtype
        y_true = (
            y_true * tf.cast((1.0 - self.label_smoothing), dtype)
            + tf.cast(self.label_smoothing, dtype) / tf.cast(num_classes, dtype)
        )

        
        # Cross entropy hesapla
        ce = tf.keras.losses.categorical_crossentropy(y_true, y_pred)
        
        # Focal weight hesapla
        p_t = tf.reduce_sum(y_true * y_pred, axis=-1)
        focal_weight = self.alpha * tf.pow((1 - p_t), self.gamma)
        
        # Focal loss
        focal_loss = focal_weight * ce
        return tf.reduce_mean(focal_loss)

def build_model(num_classes, learning_rate=1e-4, use_focal_loss=True, trainable_layers=30):
    """
    Gelişmiş model mimarisi
    
    Args:
        num_classes: Sınıf sayısı
        learning_rate: Öğrenme oranı
        use_focal_loss: Focal Loss kullanılsın mı
        trainable_layers: Kaç katman eğitilebilir olacak
    """
    # EfficientNetB0 - MobileNetV2'den daha güçlü ve daha iyi performans
    base_model = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(160, 160, 3)  # 128x128 -> 224x224 (daha fazla detay)
    )
    
    # Başlangıçta tüm katmanları dondur
    base_model.trainable = False
    
    # Belirtilen sayıda katmanı aç (progressive unfreezing için)
    for layer in base_model.layers[-trainable_layers:]:
        layer.trainable = True

    # Gelişmiş head mimarisi - 2 katmanlı derin yapı
    x = GlobalAveragePooling2D()(base_model.output)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    
    # İlk Dense katman (512 nöron) - daha büyük kapasite
    x = Dense(512, activation="relu")(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    
    # İkinci Dense katman (256 nöron) - daha karmaşık özellikler öğrenir
    x = Dense(256, activation="relu")(x)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)
    
    # Çıkış katmanı
    output = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=output)

    # Loss seçimi
    if use_focal_loss:
        # Focal Loss - zor örnekler için daha iyi
        loss_fn = FocalLoss(alpha=1.0, gamma=2.0, label_smoothing=0.1)
    else:
        # Label smoothing ile standart loss
        loss_fn = CategoricalCrossentropy(label_smoothing=0.1)
    
    # Optimizer - daha iyi convergence için
    optimizer = Adam(learning_rate=learning_rate, beta_1=0.9, beta_2=0.999, epsilon=1e-7)
    
    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=["accuracy"]
    )

    return model

def unfreeze_more_layers(model, num_layers_to_unfreeze):
    """Progressive unfreezing için daha fazla katmanı aç"""
    base_model = model.layers[0]
    
    # Tüm katmanları dondur
    base_model.trainable = False
    
    # Belirtilen sayıda katmanı aç
    for layer in base_model.layers[-num_layers_to_unfreeze:]:
        layer.trainable = True
    
    # Modeli yeniden derle
    model.compile(
        optimizer=model.optimizer,
        loss=model.loss,
        metrics=model.metrics_names
    )
    
    return model




