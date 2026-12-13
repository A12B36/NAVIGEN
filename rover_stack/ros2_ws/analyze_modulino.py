
import pandas as pd
import numpy as np

df = pd.read_csv("imu_raw_diagnostic.csv")

# 1. Sample ID and MCU timing
df["dId"] = df["sample_id"].diff()
df["dMcu_ms"] = df["mcu_timestamp_us"].diff() / 1000

df["kind"] = np.select(
    [
        df["dId"] == 1,
        df["dId"] > 1,
        df["dId"] == 0,
        df["dId"] < 0
    ],
    ["ok", "gap", "repeat", "backward"],
    default="first"
)

print("\n========== SAMPLE ID ANALYSIS ==========")
print(df["kind"].value_counts())

print("\nMissing sample count:", int(
    (df.loc[df["kind"] == "gap", "dId"] - 1).sum()
))

# 2. MCU timing: consecutive sample IDs only
ok = df[df["kind"] == "ok"]

print("\n========== MCU TIMING ==========")
print(ok["dMcu_ms"].describe(
    percentiles=[0.50, 0.99, 0.999]
))

print("MCU intervals > 15 ms:", (ok["dMcu_ms"] > 15).sum())
print("MCU intervals > 50 ms:", (ok["dMcu_ms"] > 50).sum())
print("MCU intervals > 100 ms:", (ok["dMcu_ms"] > 100).sum())

# 3. Host receive timing
df["dHost_ms"] = df["host_receive_ns"].diff() / 1e6

print("\n========== HOST RECEIVE TIMING ==========")
print(df["dHost_ms"].describe(
    percentiles=[0.50, 0.99, 0.999]
))

print("Host intervals > 15 ms:", (df["dHost_ms"] > 15).sum())
print("Host intervals > 50 ms:", (df["dHost_ms"] > 50).sum())

# 4. Detect gyro X spikes
spike = df["gx_dps"].abs() > 5

bad_id = df["kind"].isin(
    ["gap", "repeat", "backward"]
)

late = df["dMcu_ms"] > 15

# Check a window of 3 samples before and after each event
near_bad_id = (
    bad_id.astype(int)
    .rolling(7, center=True, min_periods=1)
    .max()
    .astype(bool)
)

near_late = (
    late.astype(int)
    .rolling(7, center=True, min_periods=1)
    .max()
    .astype(bool)
)

print("\n========== GYRO X SPIKE CORRELATION ==========")
print("Total GX spikes:", int(spike.sum()))
print("Spikes near ID problems:", int((spike & near_bad_id).sum()))
print("Spikes near late MCU samples:", int((spike & near_late).sum()))

# 5. Display spike neighbourhoods
print("\n========== FIRST 10 GX SPIKES ==========")

cols = [
    "sample_id", "mcu_timestamp_us",
    "dId", "dMcu_ms",
    "gx_dps", "gy_dps", "gz_dps",
    "kind"
]

print(df.loc[spike, cols].head(10).to_string(index=False))
