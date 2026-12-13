
import pandas as pd
import numpy as np
import glob
import re

# Select latest original recording only
files = glob.glob("imu_wifi_*.csv")

files = [
    f for f in files
    if re.fullmatch(r"imu_wifi_\d{8}_\d{6}\.csv", f)
]

if not files:
    raise FileNotFoundError("No original IMU recording found")

INPUT_FILE = max(files)
OUTPUT_FILE = INPUT_FILE.replace(".csv", "_gx_test.csv")

print("Input recording:", INPUT_FILE)
print("Output recording:", OUTPUT_FILE)

df = pd.read_csv(INPUT_FILE)

# IMPORTANT: Define raw before filtering
raw = df["gx_dps"].to_numpy(dtype=float)

TOLERANCE = 0.003

# Test 1: isolated double-value correction
spike_filtered = raw.copy()
spike_replaced = []

for i in range(1, len(raw) - 1):
    previous = raw[i - 1]
    current = raw[i]
    following = raw[i + 1]

    neighbours_agree = abs(previous - following) <= TOLERANCE
    isolated_double = abs(current - 2.0 * previous) <= TOLERANCE

    if neighbours_agree and isolated_double:
        spike_filtered[i] = (previous + following) / 2.0
        spike_replaced.append(i)

# Test 2: isolated zero correction
final_filtered = spike_filtered.copy()
zero_replaced = []

for i in range(1, len(raw) - 1):
    previous = raw[i - 1]
    current = raw[i]
    following = raw[i + 1]

    neighbours_agree = abs(previous - following) <= TOLERANCE

    if current == 0.0 and neighbours_agree:
        final_filtered[i] = (previous + following) / 2.0
        zero_replaced.append(i)

# Save results without changing original columns
df["gx_dps_spike_test"] = spike_filtered
df["gx_dps_spike_zero_test"] = final_filtered

df.to_csv(OUTPUT_FILE, index=False)


def report(name, values):
    print(f"\n========== {name} ==========")
    print("Mean:", np.mean(values))
    print("Std:", np.std(values))
    print("Maximum absolute:", np.max(np.abs(values)))


print("\nTotal samples:", len(raw))
print("Spike corrections:", len(spike_replaced))
print("Zero corrections:", len(zero_replaced))

report("RAW GX", raw)
report("SPIKE CORRECTED GX", spike_filtered)
report("SPIKE + ZERO CORRECTED GX", final_filtered)

print("\n========== SPIKE EXAMPLES ==========")

for i in spike_replaced[:20]:
    print(
        f"{raw[i-1]:.6f} -> {raw[i]:.6f} -> "
        f"{raw[i+1]:.6f} | New: {final_filtered[i]:.6f}"
    )

print("\n========== ZERO EXAMPLES ==========")

for i in zero_replaced[:20]:
    print(
        f"{raw[i-1]:.6f} -> {raw[i]:.6f} -> "
        f"{raw[i+1]:.6f} | New: {final_filtered[i]:.6f}"
    )

print("\nExperiment completed.")
