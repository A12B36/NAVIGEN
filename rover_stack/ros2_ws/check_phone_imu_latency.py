import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Imu
import statistics

reader = rosbag2_py.SequentialReader()
reader.open(
    rosbag2_py.StorageOptions(
        uri='phone_imu_timing_test2',
        storage_id='sqlite3'
    ),
    rosbag2_py.ConverterOptions('cdr', 'cdr')
)

delays = []

while reader.has_next():
    topic, data, bag_time = reader.read_next()

    if topic != '/phone/imu':
        continue

    msg = deserialize_message(data, Imu)

    header_ns = (
        msg.header.stamp.sec * 1_000_000_000
        + msg.header.stamp.nanosec
    )

    delays.append((bag_time - header_ns) / 1e6)

print("Samples:", len(delays))
print(f"Median delay: {statistics.median(delays):.2f} ms")
print(f"Mean delay: {statistics.mean(delays):.2f} ms")
print(f"Minimum delay: {min(delays):.2f} ms")
print(f"Maximum delay: {max(delays):.2f} ms")
print(f"Std deviation: {statistics.pstdev(delays):.2f} ms")
