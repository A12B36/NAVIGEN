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
    rosbag2_py.ConverterOptions(
        input_serialization_format='cdr',
        output_serialization_format='cdr'
    )
)

header_times = []
bag_times = []

while reader.has_next():
    topic, data, bag_time = reader.read_next()

    if topic == '/phone/imu':
        msg = deserialize_message(data, Imu)

        header_time = (
            msg.header.stamp.sec * 1_000_000_000
            + msg.header.stamp.nanosec
        )

        header_times.append(header_time)
        bag_times.append(bag_time)


def analyze(name, timestamps):
    intervals = [
        (timestamps[i] - timestamps[i-1]) / 1e6
        for i in range(1, len(timestamps))
    ]

    if not intervals:
        print(f'\n{name}: No intervals found')
        return

    print(f'\n========== {name} ==========')
    print(f'Samples: {len(timestamps)}')
    print(f'Average rate: {1000 / statistics.mean(intervals):.2f} Hz')
    print(f'Mean interval: {statistics.mean(intervals):.2f} ms')
    print(f'Median interval: {statistics.median(intervals):.2f} ms')
    print(f'Min interval: {min(intervals):.2f} ms')
    print(f'Max interval: {max(intervals):.2f} ms')
    print(f'Std deviation: {statistics.pstdev(intervals):.2f} ms')
    print(f'Intervals > 30 ms: {sum(x > 30 for x in intervals)}')
    print(f'Intervals > 50 ms: {sum(x > 50 for x in intervals)}')
    print(f'Intervals > 100 ms: {sum(x > 100 for x in intervals)}')


analyze('ROS HEADER TIMESTAMPS', header_times)
analyze('BAG RECEIVE TIMESTAMPS', bag_times)
