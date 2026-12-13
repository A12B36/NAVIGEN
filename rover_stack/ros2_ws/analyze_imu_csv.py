import pandas as pd
import numpy as np

path = "imu_raw_diagnostic.csv"
df = pd.read_csv(path)

# Calculate intervals between consecutive samples.
# MCU timestamp is a uint32 microsecond counter.
mcu = df["mcu_timestamp_us"].to_numpy(dtype=np.uint64)
host = df["host_receive_ns"].to_numpy(dtype=np.int64)
ids = df["sample_id"].to_numpy(dtype=np.int64)

mcu_dt = (np.diff(mcu.astype(np.int64)) % (2**32)) / 1000.0
host_dt = np.diff(host) / 1e6
id_diff = np.diff(ids)

def report(name, values):
    print(f"\n{name}")
    print(f"Mean:   {np.mean(values):.3f} ms")
    print(f"Median: {np.median(values):.3f} ms")
    print(f"Min:    {np.min(values):.3f} ms")
    print(f"Max:    {np.max(values):.3f} ms")
    print(f"< 5 ms: {np.sum(values < 5)}")
    print(f"> 15 ms: {np.sum(values > 15)}")
    print(f"> 50 ms: {np.sum(values > 50)}")

print("========== RECORDING SUMMARY ==========")
print("Samples:", len(df))
print("Sample ID first:", ids[0])
print("Sample ID last:", ids[-1])
print("Missing/irregular ID transitions:", np.sum(id_diff != 1))

report("MCU SAMPLE INTERVALS", mcu_dt)
report("LAPTOP RECEIVE INTERVALS", host_dt)

# Find abnormal GX measurements.
gx = df["gx_dps"].to_numpy()
spike_indices = np.where(np.abs(gx) > 5.0)[0]

print("\n========== GYRO X SPIKES ==========")
print("Threshold: |GX| > 5 degrees/second")
print("Total spikes:", len(spike_indices))

for i in spike_indices[:30]:
    print(
        f"\nRow: {i}, Sample ID: {ids[i]}, GX: {gx[i]:.3f} dps"
    )

    if i > 0:
        print(
            f"  BEFORE: MCU {mcu_dt[i-1]:.3f} ms, "
            f"Host {host_dt[i-1]:.3f} ms"
        )

    if i < len(mcu_dt):
        print(
            f"  AFTER:  MCU {mcu_dt[i]:.3f} ms, "
            f"Host {host_dt[i]:.3f} ms"
        )

print("\n========== SPIKE TIMING SUMMARY ==========")

if len(spike_indices):
    before_mcu = mcu_dt[spike_indices[spike_indices > 0] - 1]
    after_mcu = mcu_dt[spike_indices[spike_indices < len(mcu_dt)]]

    before_host = host_dt[spike_indices[spike_indices > 0] - 1]
    after_host = host_dt[spike_indices[spike_indices < len(host_dt)]]

    print("Median MCU interval before spike:",
          f"{np.median(before_mcu):.3f} ms")
    print("Median MCU interval after spike:",
          f"{np.median(after_mcu):.3f} ms")
    print("Median host interval before spike:",
          f"{np.median(before_host):.3f} ms")
    print("Median host interval after spike:",
          f"{np.median(after_host):.3f} ms")

print("\n======================================")
