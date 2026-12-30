import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

# 1. 학습 데이터 생성
# 국어, 영어, 수학 점수
x_train = np.array([
    [90, 85, 95],
    [80, 75, 85],
    [40, 50, 45],
    [30, 40, 35],
    [95, 90, 90],
    [50, 55, 45],
    [70, 80, 75],
    [20, 30, 40],
    [85, 90, 80],
    [45, 40, 50]
], dtype=np.float32)

# 합격: 1, 불합격: 0
y_train = np.array([
    [1], [1], [0], [0], [1],
    [0], [1], [0], [1], [0]
], dtype=np.float32)

# 2. 모델 생성
model = keras.Sequential([
    layers.Input(shape=(3,)),
    layers.Dense(4, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

# 3. 모델 설정
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# 4. 모델 학습
history = model.fit(
    x_train,
    y_train,
    epochs=200,
    verbose=0
)

# 5. 학습 결과
loss, accuracy = model.evaluate(x_train, y_train)

print('Loss:', loss)
print('Accuracy:', accuracy)

# 6. 새로운 학생 예측
new_student = np.array([[85, 80, 90]])

prediction = model.predict(new_student)

print('합격 확률:', prediction[0][0])

if prediction[0][0] >= 0.5:
    print('합격 예상')
else:
    print('불합격 예상')

# 7. 학습 손실 시각화
plt.plot(history.history['loss'])
plt.title('ANN Training Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.grid()
plt.show()