import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. 데이터 불러오기
iris = load_iris()

x = iris.data
y = iris.target

# 2. 데이터 표준화
scaler = StandardScaler()
x = scaler.fit_transform(x)

# 3. 학습 데이터와 테스트 데이터 분리
x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42
)

# 4. 모델 생성
model = keras.Sequential([
    layers.Input(shape=(4,)),
    layers.Dense(16, activation='relu'),
    layers.Dense(32, activation='relu'),
    layers.Dense(16, activation='relu'),
    layers.Dense(3, activation='softmax')
])

# 5. 모델 설정
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 6. 학습
history = model.fit(
    x_train,
    y_train,
    epochs=100,
    batch_size=16,
    validation_data=(x_test, y_test),
    verbose=0
)

# 7. 평가
loss, accuracy = model.evaluate(x_test, y_test)

print('Test Accuracy:', accuracy)

# 8. 예측
prediction = model.predict(x_test[:5])

print('예측 결과:', np.argmax(prediction, axis=1))
print('실제 정답:', y_test[:5])

# 9. 손실 시각화
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('DNN Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid()
plt.show()