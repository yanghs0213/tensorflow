import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import numpy as np
import matplotlib.pyplot as plt

# 1. MNIST 데이터 불러오기
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# 2. 데이터 전처리
# 0~255 -> 0~1
x_train = x_train / 255.0
x_test = x_test / 255.0

# 채널 차원 추가
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# 3. CNN 모델 생성
model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),

    # 합성곱
    layers.Conv2D(16, (3, 3), activation='relu'),

    # 풀링
    layers.MaxPooling2D((2, 2)),

    # 합성곱
    layers.Conv2D(32, (3, 3), activation='relu'),

    # 풀링
    layers.MaxPooling2D((2, 2)),

    # 1차원 변환
    layers.Flatten(),

    # 일반 신경망
    layers.Dense(64, activation='relu'),

    # 숫자 10개 분류
    layers.Dense(10, activation='softmax')
])

# 4. 모델 설정
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 5. 모델 구조 확인
model.summary()

# 6. 학습
history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2
)

# 7. 테스트
loss, accuracy = model.evaluate(x_test, y_test)

print('Test Accuracy:', accuracy)

# 8. 이미지 예측
prediction = model.predict(x_test[:10])

predicted_labels = np.argmax(prediction, axis=1)

print('예측:', predicted_labels)
print('정답:', y_test[:10])

# 9. 이미지 시각화
fig = plt.figure(figsize=(12, 5))

for i in range(10):
    axes1 = fig.add_subplot(2, 5, i + 1)

    axes1.imshow(x_test[i].squeeze(), cmap='gray')
    axes1.set_title(f'Pred: {predicted_labels[i]}')
    axes1.axis('off')

plt.show()