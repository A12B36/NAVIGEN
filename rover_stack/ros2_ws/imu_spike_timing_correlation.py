import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

bag_path = "imu_spike_diagnostic1"
typestore = get_typestore(Stores.ROS2_HUMBLE)

timestamps = []
gx_values = []

with Reader(bag_path) as reader:
    for connection, timestamp, rawdata in reader.messages():
        msg = typestore.deserialize_cdr(
            rawdata, connection.msgtype
        )

        timestamps.append(timestamp)
        gx_values.append(msg.angular_velocity.x)

t = np.array(timestamps, dtype=np.float64)
gx = np.array(gx_values)

dt_ms = np.diff(t) / 1e6

# Identify GX spikes
spikes = np.where(np.abs(gx) > 0.10)[0]

before = []
after = []

for i in spikes:
    if i > 0 and i < len(dt_ms):
        before.append(dt_ms[i - 1])
        after.append(dt_ms[i])

before = np.array(before)
after = np.array(after)

print("\n========== GX SPIKE / TIMING CORRELATION ==========")

print("Total GX spikes:", len(spikes))

print("\nIntervals BEFORE spikes:")
print("Median:", np.median(before), "ms")
print("Above 15 ms:", np.sum(before > 15))
print("Above 50 ms:", np.sum(before > 50))
print("Above 100 ms:", np.sum(before > 100))

print("\nIntervals AFTER spikes:")
print("Median:", np.median(after), "ms")
print("Below 5 ms:", np.sum(after < 5))
print("Below 2 ms:", np.sum(after < 2))

print("\nIndividual spike timing:")
for i in spikes:
    if i > 0 and i < len(dt_ms):
        print(
            f"Index {i}: "
            f"GX={gx[i]:+.4f} rad/s | "
            f"Before={dt_ms[i-1]:.3f} ms | "
            f"After={dt_ms[i]:.3f} ms"
        )

print("===================================================")
