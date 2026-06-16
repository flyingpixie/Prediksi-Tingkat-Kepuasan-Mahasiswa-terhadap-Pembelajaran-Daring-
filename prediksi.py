# =========================================================
# PREDIKSI KEPUASAN MAHASISWA TERHADAP PEMBELAJARAN DARING
# METODE:
# 1. REGRESI LINEAR
# 2. SUPPORT VECTOR MACHINE (SVR)
# =========================================================

# =========================================================
# IMPORT LIBRARY
# =========================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt

# =========================================================
# MEMBACA DATASET
# =========================================================

df = pd.read_csv("dataagis.csv")

# =========================================================
# MENAMPILKAN DATASET
# =========================================================

print("===== DATASET =====")
print(df.head())

# =========================================================
# MEMILIH FITUR (X) DAN TARGET (Y)
# =========================================================

X = df[[
    'Seberapa baik kualitas internet Anda saat mengikuti pembelajaran daring?  ',
    'Seberapa baik interaksi dosen selama pembelajaran daring?  ',
    'Seberapa mudah Anda memahami materi saat pembelajaran daring?  ',
    'Berapa rata-rata durasi kuliah daring yang Anda ikuti setiap hari?  (dalam jam)',
    'Seberapa berat tugas yang diberikan selama pembelajaran daring?  ',
    'Berapa persentase kehadiran Anda selama pembelajaran daring?  '
]]

y = df['Seberapa puas Anda terhadap pembelajaran daring secara keseluruhan?  ']

# =========================================================
# MEMBAGI DATA TRAINING DAN TESTING
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# NORMALISASI DATA UNTUK SVM
# =========================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================================================
# MODEL 1 : REGRESI LINEAR
# =========================================================

model_lr = LinearRegression()

model_lr.fit(X_train, y_train)

# Prediksi
y_pred_lr = model_lr.predict(X_test)

# =========================================================
# HASIL PREDIKSI REGRESI LINEAR
# =========================================================

hasil_lr = pd.DataFrame({
    'Data Asli': y_test.values,
    'Hasil Prediksi Regresi Linear': y_pred_lr
})

print("\n===== HASIL PREDIKSI REGRESI LINEAR =====")
print(hasil_lr)

# =========================================================
# EVALUASI REGRESI LINEAR
# =========================================================

print("\n===== EVALUASI REGRESI LINEAR =====")

print("MAE  :", mean_absolute_error(y_test, y_pred_lr))
print("MSE  :", mean_squared_error(y_test, y_pred_lr))
print("RMSE :", np.sqrt(mean_squared_error(y_test, y_pred_lr)))
print("R2 Score :", r2_score(y_test, y_pred_lr))

# =========================================================
# MODEL 2 : SUPPORT VECTOR MACHINE (SVR)
# =========================================================

model_svr = SVR(
    kernel='rbf',
    C=100,
    gamma=0.1,
    epsilon=0.1
)

model_svr.fit(X_train_scaled, y_train)

# Prediksi
y_pred_svr = model_svr.predict(X_test_scaled)

# =========================================================
# HASIL PREDIKSI SVM
# =========================================================

hasil_svr = pd.DataFrame({
    'Data Asli': y_test.values,
    'Hasil Prediksi SVM': y_pred_svr
})

print("\n===== HASIL PREDIKSI SVM =====")
print(hasil_svr)

# =========================================================
# EVALUASI SVM
# =========================================================

print("\n===== EVALUASI SUPPORT VECTOR MACHINE =====")

print("MAE  :", mean_absolute_error(y_test, y_pred_svr))
print("MSE  :", mean_squared_error(y_test, y_pred_svr))
print("RMSE :", np.sqrt(mean_squared_error(y_test, y_pred_svr)))
print("R2 Score :", r2_score(y_test, y_pred_svr))

# =========================================================
# GABUNGKAN SEMUA HASIL PREDIKSI
# =========================================================

hasil_semua = pd.DataFrame({
    'Data Asli': y_test.values,
    'Prediksi Regresi Linear': y_pred_lr,
    'Prediksi SVM': y_pred_svr
})

print("\n===== PERBANDINGAN HASIL PREDIKSI =====")
print(hasil_semua)

# =========================================================
# VISUALISASI HASIL PREDIKSI
# =========================================================

plt.figure(figsize=(12,6))

plt.plot(y_test.values, label='Data Asli', marker='o')
plt.plot(y_pred_lr, label='Prediksi Regresi Linear', marker='x')
plt.plot(y_pred_svr, label='Prediksi SVM', marker='s')

plt.title('Perbandingan Hasil Prediksi')
plt.xlabel('Data Ke-')
plt.ylabel('Tingkat Kepuasan')

plt.legend()
plt.grid(True)

plt.show()

# =========================================================
# PREDIKSI DATA BARU
# =========================================================

# Format:
# [internet, interaksi dosen, pemahaman materi,
#  durasi kuliah, beban tugas, kehadiran]

data_baru = [[
    8,
    9,
    8,
    3,
    6,
    95
]]

# =========================================================
# PREDIKSI REGRESI LINEAR
# =========================================================

pred_lr = model_lr.predict(data_baru)

# =========================================================
# PREDIKSI SVM
# =========================================================

data_baru_scaled = scaler.transform(data_baru)
pred_svr = model_svr.predict(data_baru_scaled)

# =========================================================
# OUTPUT HASIL PREDIKSI DATA BARU
# =========================================================

print("\n===== HASIL PREDIKSI DATA BARU =====")

print("Prediksi Tingkat Kepuasan (Regresi Linear) :", pred_lr[0])

print("Prediksi Tingkat Kepuasan (SVM) :", pred_svr[0])

import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))
plt.plot(y_test.values, label='Data Asli')
plt.plot(y_pred_lr, label='Prediksi Regresi Linear')
plt.legend()
plt.title('Perbandingan Data Asli dan Prediksi')
plt.show()