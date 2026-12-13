import numpy as np
import pandas as pd
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

bag_path = "imu_spike_diagnostic1"

typestore = get_typestore(Stores.ROS2_HUMBLE)

gx_values = []
gy_values = []
gz_values = []
timestamps = []

with Reader(bag_path) as reader:
    for connection, timestamp, rawdata in reader.messages():
        msg = typestore.deserialize_cdr(
            rawdata, connection.msgtype
        )

        gx_values.append(msg.angular_velocity.x)
        gy_values.append(msg.angular_velocity.y)
        gz_values.append(msg.angular_velocity.z)
        timestamps.append(timestamp)

gx = np.array(gx_values)
gy = np.array(gy_values)
gz = np.array(gz_values)

print("\n========== GYROSCOPE ANALYSIS ==========")

for name, values in [
    ("GX", gx),
    ("GY", gy),
    ("GZ", gz)
]:
    print(f"\n{name}")
    print("Mean:", np.mean(values))
    print("Standard deviation:", np.std(values))
    print("Minimum:", np.min(values))
    print("Maximum:", np.max(values))

    spikes = np.where(np.abs(values) > 0.10)[0]

    print("Spikes above 0.10 rad/s:", len(spikes))

    for i in spikes[:30]:
        print(
            f"Sample {i}: {values[i]:.6f} rad/s"
        )

print("\n========================================")
