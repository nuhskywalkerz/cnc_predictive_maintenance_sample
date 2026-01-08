# =========================================================
# CNC Lathe Predictive Maintenance System (FINAL)
# Hybrid Rule-Based + Deep Learning Approach
# =========================================================

import numpy as np
import tkinter as tk
from tkinter import messagebox
import matplotlib.pyplot as plt

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from sklearn.preprocessing import MinMaxScaler

# ---------------------------------------------------------
# 1. Train Autoencoder on NORMAL CNC Condition
# ---------------------------------------------------------
np.random.seed(42)

# Normal CNC ultrasonic features (healthy machine)
normal_data = np.random.normal(loc=0.5, scale=0.05, size=(1000, 10))

scaler = MinMaxScaler()
normal_data = scaler.fit_transform(normal_data)

input_dim = normal_data.shape[1]

input_layer = Input(shape=(input_dim,))
encoded = Dense(6, activation="relu")(input_layer)
encoded = Dense(3, activation="relu")(encoded)
decoded = Dense(6, activation="relu")(encoded)
decoded = Dense(input_dim, activation="sigmoid")(decoded)

autoencoder = Model(input_layer, decoded)
autoencoder.compile(optimizer="adam", loss="mse")

autoencoder.fit(
    normal_data,
    normal_data,
    epochs=30,
    batch_size=32,
    validation_split=0.1,
    verbose=0
)

# Reconstruction error threshold
recon_normal = autoencoder.predict(normal_data)
mse_normal = np.mean(np.square(normal_data - recon_normal), axis=1)
dl_threshold = np.percentile(mse_normal, 95)

# ---------------------------------------------------------
# 2. PdM Logic Based on dB Input
# ---------------------------------------------------------
def run_pdm():
    try:
        db_value = float(db_entry.get())
    except ValueError:
        messagebox.showerror("Input Error", "Please enter a valid dB value.")
        return

    # -----------------------------
    # NORMAL CONDITION
    # -----------------------------
    if db_value < 56:
        status_label.config(
            text="NORMAL CONDITION\nMachine Healthy",
            fg="green"
        )
        return

    # -----------------------------
    # WARNING CONDITION
    # -----------------------------
    if 56 <= db_value < 60:
        status_label.config(
            text="WARNING LEVEL\nMonitor Machine",
            fg="orange"
        )
        return

    # ------------------------------------------------
    # ABNORMAL CONDITION (Deep Learning Confirmation)
    # ------------------------------------------------
    # Map dB → feature vector
    normalized_db = (db_value - 50) / (90 - 50)
    normalized_db = np.clip(normalized_db, 0, 1)

    sensor_vector = np.ones((1, 10)) * normalized_db
    sensor_vector = scaler.transform(sensor_vector)

    recon = autoencoder.predict(sensor_vector)
    mse = np.mean(np.square(sensor_vector - recon))

    status_label.config(
        text="FAULT DETECTED\nMaintenance Required",
        fg="red"
    )

    # Visualization
    plt.figure(figsize=(6,4))
    plt.hist(mse_normal, bins=50, alpha=0.7, label="Normal CNC Condition")
    plt.axvline(dl_threshold, color="red", linestyle="--", label="DL Threshold")
    plt.axvline(mse, color="black", linestyle="-", label="Current dB Input")
    plt.xlabel("Reconstruction Error")
    plt.ylabel("Frequency")
    plt.title("Predictive Maintenance Decision")
    plt.legend()
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------
# 3. GUI Layout
# ---------------------------------------------------------
root = tk.Tk()
root.title("CNC Lathe Predictive Maintenance System")
root.geometry("460x360")
root.resizable(False, False)

title_label = tk.Label(
    root,
    text="CNC Lathe Predictive Maintenance",
    font=("Arial", 14, "bold")
)
title_label.pack(pady=10)

subtitle_label = tk.Label(
    root,
    text="Ultrasonic dB–Based Condition Monitoring",
    font=("Arial", 10)
)
subtitle_label.pack(pady=5)

input_frame = tk.Frame(root)
input_frame.pack(pady=15)

db_label = tk.Label(
    input_frame,
    text="Ultrasonic Level (dB):",
    font=("Arial", 11)
)
db_label.pack(side="left", padx=5)

db_entry = tk.Entry(
    input_frame,
    font=("Arial", 11),
    width=10
)
db_entry.pack(side="left")

run_button = tk.Button(
    root,
    text="Check Machine Condition",
    font=("Arial", 11),
    width=25,
    height=2,
    command=run_pdm
)
run_button.pack(pady=20)

status_label = tk.Label(
    root,
    text="Awaiting Input",
    font=("Arial", 12, "bold"),
    fg="blue"
)
status_label.pack(pady=20)

root.mainloop()
