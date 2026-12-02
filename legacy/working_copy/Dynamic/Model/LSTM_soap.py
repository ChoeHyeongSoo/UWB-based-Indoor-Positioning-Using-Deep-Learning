import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
from sklearn.metrics import mean_squared_error

# 데이터 불러오기
df_toa = pd.read_csv('dsets/new/noise_TOA.csv')
df_loc = pd.read_csv('dsets/new/loc_tag.csv')

# 훈련 및 테스트 데이터로 분할
train_size = 2000
train_toa, test_toa = df_toa[:train_size], df_toa[train_size:]
train_loc, test_loc = df_loc.iloc[:train_size, :2], df_loc.iloc[train_size:, :2]  # 처음 2개의 열만 선택


# LSTM 입력 데이터 준비
def prepare_data(toa_data, loc_data, time_steps):
    X, y = [], []
    for i in range(len(toa_data) - time_steps):
        X.append(toa_data[i:(i + time_steps), :])
        y.append(loc_data[i + time_steps, :])
    return np.array(X), np.array(y)

time_steps = 10
X_train, y_train = prepare_data(train_toa.to_numpy(), train_loc.to_numpy(), time_steps)
X_test, y_test = prepare_data(test_toa.to_numpy(), test_loc.to_numpy(), time_steps)

# LSTM 모델 정의
model = Sequential([
    LSTM(50, input_shape=(X_train.shape[1], X_train.shape[2])),
    Dense(2)
])
model.compile(optimizer='adam', loss='mse')

# LSTM 모델 훈련
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test), verbose=2, shuffle=False)

# 예측 수행
y_pred = model.predict(X_test)

# 실제값과 예측값 비교하여 정확도 출력
mse = mean_squared_error(y_test, y_pred)
print('Mean Squared Error:', mse)

# 플롯으로 시각화
plt.figure(figsize=(12, 6))
plt.plot(y_test[:, 0], label='Actual X')
plt.plot(y_pred[:, 0], label='Predicted X')
plt.plot(y_test[:, 1], label='Actual Y')
plt.plot(y_pred[:, 1], label='Predicted Y')
plt.legend()
plt.show()