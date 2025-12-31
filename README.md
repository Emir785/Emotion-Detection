# Emotion Detection

Yapay zeka tabanlı gerçek zamanlı duygu tanıma (emotion detection) projesi. EfficientNetB0 mimarisi kullanılarak 7 farklı duygu sınıfını (angry, disgust, fear, happy, sad, surprise, neutral) tespit eder.

## 🚀 Özellikler

- **EfficientNetB0** tabanlı derin öğrenme modeli
- **Focal Loss** ile zor örnekler üzerinde odaklanma
- **MixUp ve CutMix** data augmentation teknikleri
- **Progressive Unfreezing** ile fine-tuning stratejisi
- **Warmup + Cosine Annealing** learning rate scheduler
- Gerçek zamanlı webcam ile duygu tanıma

## 📋 Gereksinimler

- Python 3.10+
- TensorFlow 2.10+
- OpenCV
- NumPy
- scikit-learn

## 🛠️ Kurulum

1. Repository'yi klonlayın:
```bash
git clone https://github.com/Emir785/Emotion-Detection.git
cd Emotion-Detection
```

2. Virtual environment oluşturun:
```bash
python -m venv venv
```

3. Virtual environment'ı aktifleştirin:
```bash
# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

4. Bağımlılıkları yükleyin:
```bash
pip install -r requirements.txt
```

## 📁 Proje Yapısı

```
emotion-detection/
├── src/
│   ├── model.py          # Model mimarisi ve Focal Loss
│   ├── dataset.py        # Veri yükleme ve augmentation
│   ├── train.py          # Eğitim scripti
│   └── realtime.py       # Gerçek zamanlı tahmin
├── data/
│   ├── train/            # Eğitim verileri
│   └── test/             # Test verileri
├── saved_models/         # Eğitilmiş modeller
├── requirements.txt      # Python bağımlılıkları
└── README.md
```

## 🎯 Kullanım

### Model Eğitimi

```bash
cd src
python train.py
```

Eğitim parametreleri `train.py` dosyasında ayarlanabilir:
- `batch_size`: Batch boyutu (varsayılan: 32)
- `initial_epochs`: İlk aşama epoch sayısı (varsayılan: 15)
- `fine_tune_epochs`: Fine-tuning epoch sayısı (varsayılan: 10)
- `use_focal_loss`: Focal Loss kullanımı (varsayılan: True)
- `progressive_unfreezing`: Progressive unfreezing (varsayılan: True)

### Gerçek Zamanlı Tahmin

```bash
cd src
python realtime.py
```

Webcam açılacak ve yüz tespiti yapılarak duygu tahmini gösterilecektir. Çıkmak için `q` tuşuna basın.

## 🧠 Model Mimarisi

- **Base Model**: EfficientNetB0 (ImageNet pretrained)
- **Head**: GlobalAveragePooling2D + 2 Dense katman (512, 256 nöron)
- **Loss Function**: Focal Loss (alpha=1.0, gamma=2.0, label_smoothing=0.1)
- **Optimizer**: Adam (learning_rate=1e-4)
- **Input Size**: 160x160x3

## 📊 Duygu Sınıfları

1. Angry (Öfkeli)
2. Disgust (İğrenme)
3. Fear (Korku)
4. Happy (Mutlu)
5. Sad (Üzgün)
6. Surprise (Şaşkın)
7. Neutral (Nötr)

## 🔧 Gelişmiş Özellikler

- **Mixed Precision Training**: FP16 ile hızlı eğitim
- **Data Augmentation**: MixUp ve CutMix teknikleri
- **Class Weighting**: Dengesiz veri setleri için
- **Early Stopping**: Overfitting önleme
- **Model Checkpointing**: En iyi model kaydetme

## 📝 Notlar

- Model dosyaları (.h5) ve veri seti GitHub'a yüklenmemiştir (çok büyük dosyalar)
- Eğitim için kendi veri setinizi `data/train` ve `data/test` klasörlerine yerleştirmeniz gerekir
- GPU kullanımı önerilir (CUDA + cuDNN gerekli)

## 📄 Lisans

Bu proje açık kaynak kodludur.

## 👤 Yazar

Emir785

## 🙏 Teşekkürler

- EfficientNet mimarisi için TensorFlow ekibine
- FER2013 ve diğer duygu tanıma veri setlerini hazırlayanlara

