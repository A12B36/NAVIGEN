
import pandas as pd
import numpy as np
import glob

files = sorted(glob.glob("imu_wifi_*.csv"))

if not files:
    raise FileNotFoundError("No Wi-Fi IMU CSV found")

filename = files[-1]
df = pd.read_csv(filename)

print("File:", filename)
print("Total samples:", len(df))

# MCU timestamp intervals
dt_mcu = np.diff(df["mcu_timestamp_us"].to_numpy()) / 1000.0

# Host arrival intervals
dt_host = np.diff(
    df["host_receive_time_ns"].to_numpy()
) / 1e6

# Sample ID differences
did = np.diff(df["sample_id"].to_numpy())

print("\n========== SAMPLE ID ==========")
print("Missing IDs:", np.sum(np.maximum(did - 1, 0)))
print("Non-consecutive intervals:", np.sum(did != 1))

print("\n========== MCU TIMING ==========")
print("Mean:", np.mean(dt_mcu), "ms")
print("Median:", np.median(dt_mcu), "ms")
print("Std:", np.std(dt_mcu), "ms")
print("Min:", np.min(dt_mcu), "ms")
print("Max:", np.max(dt_mcu), "ms")
print(">15 ms:", np.sum(dt_mcu > 15))
print(">20 ms:", np.sum(dt_mcu > 20))

print("\n========== HOST ARRIVAL TIMING ==========")
print("Mean:", np.mean(dt_host), "ms")
print("Median:", np.median(dt_host), "ms")
print("Std:", np.std(dt_host), "ms")
print("Min:", np.min(dt_host), "ms")
print("Max:", np.max(dt_host), "ms")
print(">15 ms:", np.sum(dt_host > 15))
print(">50 ms:", np.sum(dt_host > 50))

print("\n========== ACCELEROMETER ==========")
for axis in ["ax_g", "ay_g", "az_g"]:
    print(
        axis,
        "mean:", df[axis].mean(),
        "std:", df[axis].std()
    )

acc_norm = np.sqrt(
    df["ax_g"]**2 +
    df["ay_g"]**2 +
    df["az_g"]**2
)

print("Mean acceleration magnitude:", acc_norm.mean(), "g")

print("\n========== GYROSCOPE ==========")
for axis in ["gx_dps", "gy_dps", "gz_dps"]:
    print(
        axis,
        "mean:", df[axis].mean(),
        "std:", df[axis].std(),
        "max_abs:", df[axis].abs().max()
    )
