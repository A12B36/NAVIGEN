import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

typestore = get_typestore(Stores.ROS2_HUMBLE)

timestamps = []

with Reader("imu_spike_diagnostic1") as reader:
    for connection, timestamp, rawdata in reader.messages():
        timestamps.append(timestamp)

t = np.array(timestamps, dtype=np.float64)

dt_ms = np.diff(t) / 1e6

print("\n========== TIMING ANALYSIS ==========")
print("Total samples:", len(t))
print("Mean interval:", np.mean(dt_ms), "ms")
print("Median interval:", np.median(dt_ms), "ms")
print("Minimum interval:", np.min(dt_ms), "ms")
print("Maximum interval:", np.max(dt_ms), "ms")

print("\nIntervals below 5 ms:", np.sum(dt_ms < 5))
print("Intervals between 5 and 15 ms:",
      np.sum((dt_ms >= 5) & (dt_ms <= 15)))
print("Intervals above 15 ms:", np.sum(dt_ms > 15))

print("\nLargest 15 intervals:")
for i in np.argsort(dt_ms)[-15:][::-1]:
    print(f"Sample {i} -> {i+1}: {dt_ms[i]:.3f} ms")

print("====================================")
