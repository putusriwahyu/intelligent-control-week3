import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import cv2, numpy as np, matplotlib.pyplot as plt, datetime, json, os

# Path model dan label
MODEL_PATH = "cnn_model.h5"
LABEL_PATH = "class_labels.json"

# Training jika model belum ada
if not os.path.exists(MODEL_PATH) or not os.path.exists(LABEL_PATH):
    print("Model belum ada, training dulu...")

    train_dir = "dataset/seg_train/seg_train"
    val_dir = "dataset/seg_test/seg_test"

    train_datagen = ImageDataGenerator(rescale=1./255, rotation_range=20,
                                       zoom_range=0.2, horizontal_flip=True)
    val_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        train_dir, target_size=(150, 150), batch_size=32, class_mode='categorical')
    val_generator = val_datagen.flow_from_directory(
        val_dir, target_size=(150, 150), batch_size=32, class_mode='categorical')

    model = Sequential([
        Input(shape=(150, 150, 3)),
        Conv2D(32, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(6, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(train_generator, validation_data=val_generator, epochs=10)

    # Simpan model dan label
    model.save(MODEL_PATH)
    with open(LABEL_PATH, "w") as f:
        json.dump(train_generator.class_indices, f)

else:
    print("Model sudah tersedia, langsung load.")

# === Load Model & Label ===
model = load_model(MODEL_PATH)
with open(LABEL_PATH, "r") as f:
    class_dict = json.load(f)
class_labels = {v: k for k, v in class_dict.items()}

# Kamera dan Luxmeter
cap = cv2.VideoCapture(0)
LUX_CALIBRATION_FACTOR = 2.5
lux_values = []
last_frame = None

def categorize_lux(lux):
    if lux < 60: return "Gelap"
    elif lux < 150: return "Redup"
    elif lux < 250: return "Sedang"
    elif lux < 350: return "Cukup Terang"
    else: return "Terang"

print("'q' untuk keluar...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    last_frame = frame.copy()

    # Night Vision
    night_vision = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    night_vision = cv2.applyColorMap(night_vision, cv2.COLORMAP_JET)

    # Preprocessing untuk CNN
    img = cv2.resize(frame, (150, 150))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    # Prediksi kelas
    pred = model.predict(img, verbose=0)
    label = class_labels[np.argmax(pred)]

    # Hitung lux
    R, G, B = frame[:,:,2], frame[:,:,1], frame[:,:,0]
    luminance = (0.2126*R + 0.7152*G + 0.0722*B).mean()
    lux_value = luminance * LUX_CALIBRATION_FACTOR
    category = categorize_lux(lux_value)

    lux_values.append(lux_value)

    # Tampilkan hasil
    cv2.putText(frame, f'Class: {label}', (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.putText(frame, f'Lux: {lux_value:.2f} ({category})', (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    cv2.imshow("Frame", frame)
    cv2.imshow("Night Vision", night_vision)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# Grafik Luminance 
if last_frame is not None:
    yuv = cv2.cvtColor(last_frame, cv2.COLOR_BGR2YUV)
    luminance = yuv[:,:,0]

    plt.figure(figsize=(8,6))
    hist_y = cv2.calcHist([luminance], [0], None, [256], [0,256])
    plt.plot(hist_y, color='black')

    avg_luminance = np.mean(luminance)
    plt.title(f"Luminance Histogram\nBrightness: {avg_luminance:.2f}")
    plt.xlabel("Intensitas Luminance")
    plt.ylabel("Jumlah Piksel")

    current_time = datetime.datetime.now().strftime("%d-%m-%Y %H:%M:%S")
    plt.figtext(0.02, 0.01, f"Generated on: {current_time}",
                fontsize=10, style='italic', color='black', ha='left')

    plt.tight_layout()
    plt.show()
