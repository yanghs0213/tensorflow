import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import numpy as np
import matplotlib.pyplot as plt

# 1. 가상 시계열 데이터 생성
data = np.sin(np.arange(0, 1000) * 0.05)

# 2. 입력 데이터 생성
x = []
y = []

for i in range(len(data) - 5):

    x.append(data[i:i+5])
    y.append(data[i+5])

x = np.array(x)
y = np.array(y)

# RNN 입력 형태
x = x.reshape(-1, 5, 1)

# 3. 학습 / 테스트 분리
split = int(len(x) * 0.8)

x_train = x[:split]
y_train = y[:split]

x_test = x[split:]
y_test = y[split:]

# 4. RNN 모델
model = keras.Sequential([
    layers.Input(shape=(5, 1)),
    layers.SimpleRNN(16),
    layers.Dense(1)
])

# 5. 모델 설정
model.compile(
    optimizer='adam',
    loss='mse'
)

# 6. 학습
history = model.fit(
    x_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    verbose=0
)

# 7. 예측
prediction = model.predict(x_test)

# 8. 실제값과 예측값 비교
plt.figure(figsize=(12, 5))

plt.plot(y_test[:100], label='Actual')
plt.plot(prediction[:100], label='Prediction')

plt.title('RNN Time Series Prediction')
plt.xlabel('Time')
plt.ylabel('Value')
plt.legend()
plt.grid()
plt.show()

# 9. 손실 시각화
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')

plt.title('RNN Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()