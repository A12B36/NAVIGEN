
import pandas as pd
import numpy as np

INPUT_FILE = "imu_wifi_20261129_213529.csv"
OUTPUT_FILE = "imu_wifi_20261129_213529_gx_rows_removed.csv"

df = pd.read_csv(INPUT_FILE)

# Values to eliminate
targets = [-0.183105, -0.244141, 0.061035]

# Floating-point tolerant comparison
gx = df["gx_dps"].to_numpy()

remove_mask = np.zeros(len(df), dtype=bool)

for value in targets:
    remove_mask |= np.isclose(gx, value, atol=0.00001, rtol=0)

removed = df[remove_mask].copy()
filtered = df[~remove_mask].copy()

filtered.to_csv(OUTPUT_FILE, index=False)

print("=" * 55)
print("ROW REMOVAL SUMMARY")
print("=" * 55)

print("Original rows:", len(df))
print("Removed rows:", len(removed))
print("Remaining rows:", len(filtered))

print("\nRemoved GX distribution:")
print(removed["gx_dps"].value_counts().sort_index())

columns = ["ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"]

print("\n" + "=" * 55)
print("SENSOR STATISTICS BEFORE AND AFTER")
print("=" * 55)

for col in columns:
    print(f"\n{col}")
    print("BEFORE:")
    print(df[col].describe().to_string())
    print("\nAFTER:")
    print(filtered[col].describe().to_string())

print("\nFiltered file:", OUTPUT_FILE)
