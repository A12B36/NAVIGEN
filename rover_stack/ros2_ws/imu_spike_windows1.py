import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

bag_path = "imu_spike_diagnostic1"
typestore = get_typestore(Stores.ROS2_HUMBLE)

samples = []

with Reader(bag_path) as reader:
    for connection, timestamp, rawdata in reader.messages():
        msg = typestore.deserialize_cdr(
            rawdata, connection.msgtype
        )

        samples.append((
            timestamp,
            msg.angular_velocity.x,
            msg.angular_velocity.y,
            msg.angular_velocity.z
        ))

gx = np.array([s[1] for s in samples])

spikes = np.where(np.abs(gx) > 0.10)[0]

print("Total samples:", len(samples))
print("Total GX spikes:", len(spikes))

for index in spikes[:10]:
    print(f"\n========== SPIKE AT SAMPLE {index} ==========")

    start = max(0, index - 2)
    end = min(len(samples), index + 3)

    for i in range(start, end):
        timestamp, x, y, z = samples[i]

        print(
            f"Sample {i:6d} | "
            f"GX: {x:+.6f} | "
            f"GY: {y:+.6f} | "
            f"GZ: {z:+.6f}"
        )

        if i > start:
            dt = (timestamp - samples[i-1][0]) / 1e6
            print(f"             Time interval: {dt:.3f} ms")
