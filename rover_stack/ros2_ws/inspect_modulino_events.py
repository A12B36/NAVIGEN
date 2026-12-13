
import pandas as pd
import numpy as np

df = pd.read_csv("imu_raw_diagnostic.csv")

df["dId"] = df["sample_id"].diff()
df["dMcu_ms"] = df["mcu_timestamp_us"].diff() / 1000

# Identify GX spikes
spikes = df.index[df["gx_dps"].abs() > 5].tolist()

print("\n========== ALL GX SPIKES ==========")

for i in spikes:
    print("\nSpike at row:", i)
    print(df.loc[max(0, i-2):min(len(df)-1, i+2),
                 ["sample_id", "dId", "dMcu_ms",
                  "gx_dps", "gy_dps", "gz_dps"]].to_string())

# Identify missing ID events
gaps = df.index[df["dId"] > 1].tolist()

print("\n========== ID GAP EVENTS ==========")

for i in gaps[:20]:
    print("\nGap at row:", i)
    print(df.loc[max(0, i-1):min(len(df)-1, i+1),
                 ["sample_id", "dId", "dMcu_ms",
                  "gx_dps", "gy_dps", "gz_dps"]].to_string())

print("\nTotal gap events:", len(gaps))
print("Total GX spikes:", len(spikes))

