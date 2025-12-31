from dataset import load_datasets, mixup_data, cutmix_data
from model import build_model, unfreeze_more_layers
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, LearningRateScheduler, CSVLogger
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, precision_recall_fscore_support
import numpy as np
import os
import math
import tensorflow as tf

# Mixed precision training için
tf.keras.mixed_precision.set_global_policy('mixed_float16')

class WarmupCosineDecay(LearningRateScheduler):
    """Warmup + Cosine Annealing learning rate scheduler"""
    def __init__(self, initial_lr, warmup_epochs, total_epochs, verbose=0):
        self.initial_lr = initial_lr
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        super().__init__(self.schedule, verbose=verbose)
    
    def schedule(self, epoch, lr):
        if epoch < self.warmup_epochs:
            # Warmup: linear increase
            return self.initial_lr * (epoch + 1) / self.warmup_epochs
        else:
            # Cosine annealing
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            return self.initial_lr * 0.5 * (1 + math.cos(math.pi * progress))

def train_with_mixup(model, train_gen, val_gen, epochs, callbacks, use_cutmix=False, initial_epoch=0):
    """MixUp/CutMix ile custom training loop"""
    steps_per_epoch = len(train_gen)
    validation_steps = len(val_gen)
    
    print(f"Training with MixUp/CutMix - Steps per epoch: {steps_per_epoch}, Validation steps: {validation_steps}")
    
    # Loss fonksiyonu
    if hasattr(model, 'compiled_loss') and model.compiled_loss:
        loss_fn = model.compiled_loss
    else:
        loss_fn = model.loss
    
    # Callback'leri başlat
    for callback in callbacks:
        if hasattr(callback, 'set_model'):
            callback.set_model(model)
        if hasattr(callback, 'set_params'):
            callback.set_params({
                'epochs': epochs,
                'steps': steps_per_epoch,
                'verbose': 1,
                'do_validation': True,
                'metrics': ['loss', 'accuracy', 'val_loss', 'val_accuracy']
            })
    
    history = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}
    
    for epoch in range(initial_epoch, initial_epoch + epochs):
        print(f"\nEpoch {epoch+1}/{initial_epoch + epochs}")
        
        # Epoch başlangıcı
        for callback in callbacks:
            if hasattr(callback, 'on_epoch_begin'):
                callback.on_epoch_begin(epoch)
        
        epoch_loss = []
        epoch_acc = []
        
        # Training
        for step in range(steps_per_epoch):
            if step % 50 == 0:
                print(f"  Step {step}/{steps_per_epoch}", end='\r')
            
            # Batch al
            x_batch, y_batch = next(train_gen)
            x_batch = tf.cast(x_batch, tf.float32)
            y_batch = tf.cast(y_batch, tf.float32)
            
            # MixUp/CutMix uygula (%50 ihtimalle)
            use_aug = np.random.rand() < 0.5
            if use_aug:
                # NumPy array'e çevir
                x_np = x_batch.numpy()
                y_np = y_batch.numpy()
                
                if use_cutmix and np.random.rand() < 0.5:
                    # CutMix
                    x_np, y_a_np, y_b_np, lam = cutmix_data(x_np, y_np, alpha=1.0)
                else:
                    # MixUp
                    x_np, y_a_np, y_b_np, lam = mixup_data(x_np, y_np, alpha=0.2)
                
                # TensorFlow tensor'e çevir
                x_batch = tf.cast(x_np, tf.float32)
                y_a = tf.cast(y_a_np, tf.float32)
                y_b = tf.cast(y_b_np, tf.float32)
                
                # Training step
                with tf.GradientTape() as tape:
                    y_pred = model(x_batch, training=True)
                    loss_a = loss_fn(y_a, y_pred)
                    loss_b = loss_fn(y_b, y_pred)
                    loss = lam * loss_a + (1 - lam) * loss_b
                    
                    
                   
                
                # Gradient update
                gradients = tape.gradient(loss, model.trainable_variables)
                model.optimizer.apply_gradients(zip(gradients, model.trainable_variables))
                
                # Metrikler için y_batch kullan (karışık label)
                y_mixed = lam * y_a + (1 - lam) * y_b
            else:
                # Normal training
                with tf.GradientTape() as tape:
                    y_pred = model(x_batch, training=True)
                    loss = loss_fn(y_batch, y_pred)
                    
                   
                
                # Gradient update
                gradients = tape.gradient(loss, model.trainable_variables)
                model.optimizer.apply_gradients(zip(gradients, model.trainable_variables))
                
                y_mixed = y_batch
            
            # Metrikleri hesapla
            acc = tf.keras.metrics.categorical_accuracy(y_mixed, y_pred)
            epoch_loss.append(float(loss))
            epoch_acc.append(float(tf.reduce_mean(acc)))
        
        print(f"  Training completed")
        
        # Validation
        print(f"  Validating...", end='\r')
        val_loss = []
        val_acc = []
        for step in range(validation_steps):
            x_val, y_val = next(val_gen)
            x_val = tf.cast(x_val, tf.float32)
            y_val = tf.cast(y_val, tf.float32)
            y_pred = model(x_val, training=False)
            loss = loss_fn(y_val, y_pred)
            acc = tf.keras.metrics.categorical_accuracy(y_val, y_pred)
            val_loss.append(float(tf.reduce_mean(loss)))
            val_acc.append(float(tf.reduce_mean(acc)))
        
        # Epoch sonu metrikleri
        train_loss = np.mean(epoch_loss)
        train_acc = np.mean(epoch_acc)
        val_loss_mean = np.mean(val_loss)
        val_acc_mean = np.mean(val_acc)
        
        history['loss'].append(train_loss)
        history['accuracy'].append(train_acc)
        history['val_loss'].append(val_loss_mean)
        history['val_accuracy'].append(val_acc_mean)
        
        logs = {
            'loss': train_loss,
            'accuracy': train_acc,
            'val_loss': val_loss_mean,
            'val_accuracy': val_acc_mean
        }
        
        print(f"Epoch {epoch+1}/{initial_epoch + epochs} - loss: {train_loss:.4f} - accuracy: {train_acc:.4f} - val_loss: {val_loss_mean:.4f} - val_accuracy: {val_acc_mean:.4f}")
        
        # Callback'leri çağır
        for callback in callbacks:
            if hasattr(callback, 'on_epoch_end'):
                callback.on_epoch_end(epoch, logs=logs)
    
    return type('History', (), history)()

class MetricsCallback(tf.keras.callbacks.Callback):
    """Detaylı metrikleri hesaplayan callback"""
    def __init__(self, validation_data, class_names):
        super().__init__()
        self.validation_data = validation_data
        self.class_names = class_names
    
    def on_epoch_end(self, epoch, logs=None):
        # Validation set üzerinde tahmin yap
        x_val, y_val = next(iter(self.validation_data))
        y_pred = self.model.predict(x_val, verbose=0)
        
        y_true_classes = np.argmax(y_val, axis=1)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        # Precision, Recall, F1-score hesapla
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true_classes, y_pred_classes, average='weighted', zero_division=0
        )
        
        logs['val_precision'] = precision
        logs['val_recall'] = recall
        logs['val_f1'] = f1
        
        print(f" - val_precision: {precision:.4f} - val_recall: {recall:.4f} - val_f1: {f1:.4f}")

def train_model(
    batch_size=32,
    initial_epochs=15,
    fine_tune_epochs=10,
    use_mixup=True,
    use_cutmix=True,
    use_focal_loss=True,
    progressive_unfreezing=True
):
    """
    Gelişmiş eğitim fonksiyonu
    
    Args:
        batch_size: Batch boyutu
        initial_epochs: İlk aşama epoch sayısı (dondurulmuş katmanlarla)
        fine_tune_epochs: Fine-tuning epoch sayısı (tüm katmanlarla)
        use_mixup: MixUp augmentation kullan
        use_cutmix: CutMix augmentation kullan
        use_focal_loss: Focal Loss kullan
        progressive_unfreezing: Progressive unfreezing stratejisi kullan
    """
    
    train_dir = "../data/train"
    test_dir  = "../data/test"

    train_ds, test_ds, class_names = load_datasets(
    train_dir=train_dir,
    test_dir=test_dir,
    batch_size=batch_size,
    img_size=(160, 160)
)
   
    num_classes = len(class_names)

    
    
    

    # Model oluştur (başlangıçta sadece son 30 katman trainable)
    model = build_model(
    num_classes=num_classes,
    learning_rate=1e-4,
    use_focal_loss=use_focal_loss,
    trainable_layers=20
)

    os.makedirs("../saved_models", exist_ok=True)

    checkpoint = ModelCheckpoint(
        "../saved_models/mbv2_emotion_best.h5",
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=15,  # 10 -> 15 (daha fazla şans)
        restore_best_weights=True,
        verbose=1
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=7,
        min_lr=1e-7,
        verbose=1
    )

    # Warmup + Cosine Annealing scheduler
    total_epochs = initial_epochs + fine_tune_epochs if progressive_unfreezing else initial_epochs
    warmup_cosine_lr = WarmupCosineDecay(
        initial_lr=1e-4,
        warmup_epochs=5,  # İlk 5 epoch warmup
        total_epochs=total_epochs,
        verbose=1
    )

    # CSV logger
    csv_logger = CSVLogger("../saved_models/training_log.csv", append=True)

    # Metrikler callback
    
    metrics_callback = MetricsCallback(test_ds, class_names)

    callbacks = [checkpoint, early_stop, reduce_lr, warmup_cosine_lr, csv_logger, metrics_callback]

    print("=" * 60)
    print("AŞAMA 1: İlk Eğitim (Son 30 katman trainable)")
    print("=" * 60)
    
    # MixUp/CutMix kullanılıyorsa custom training loop, değilse normal fit
    if use_mixup or use_cutmix:
        # Custom training loop ile MixUp/CutMix
        history1 = train_with_mixup(
            model, train_gen, test_gen, initial_epochs, 
            callbacks, use_cutmix
        )
    else:
        # Normal training
        history1 = model.fit(
            train_ds,
            validation_data=test_ds,
            epochs=initial_epochs,
           
            callbacks=callbacks,
            verbose=1
        )

    if progressive_unfreezing:
        print("\n" + "=" * 60)
        print("AŞAMA 2: Fine-tuning (Tüm katmanlar trainable)")
        print("=" * 60)
        
        # Daha fazla katmanı aç (tüm katmanları)
        model = unfreeze_more_layers(model, num_layers_to_unfreeze=len(model.layers[0].layers))
        
        # Learning rate'i düşür (fine-tuning için)
        model.optimizer.learning_rate.assign(1e-5)
        
        # Fine-tuning için yeni callbacks
        checkpoint_ft = ModelCheckpoint(
            "../saved_models/mbv2_emotion_best_ft.h5",
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        )
        
        early_stop_ft = EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        
        warmup_cosine_lr_ft = WarmupCosineDecay(
            initial_lr=1e-5,
            warmup_epochs=3,
            total_epochs=fine_tune_epochs,
            verbose=1
        )
        
        callbacks_ft = [checkpoint_ft, early_stop_ft, reduce_lr, warmup_cosine_lr_ft, csv_logger, metrics_callback]
        
        # Fine-tuning
        if use_mixup or use_cutmix:
            history2 = train_with_mixup(
                model, train_gen, test_gen, fine_tune_epochs,
                callbacks_ft, use_cutmix, initial_epoch=initial_epochs
            )
        else:
            history2 = model.fit(
                train_gen,
                validation_data=test_gen,
                epochs=fine_tune_epochs,
                
                callbacks=callbacks_ft,
                verbose=1,
                initial_epoch=initial_epochs
            )

    model.save("../saved_models/mbv2_emotion_last.h5")
    print("\nEğitim tamamlandı!")
    print(f"En iyi model: ../saved_models/mbv2_emotion_best.h5")

if __name__ == "__main__":
    train_model(
        batch_size=32,
        initial_epochs=15,
        fine_tune_epochs=10,
        use_mixup=False,  # Geçici olarak devre dışı (custom loop sorunları nedeniyle)
        use_cutmix=False,  # Geçici olarak devre dışı
        use_focal_loss=True,
        progressive_unfreezing=True
    )








