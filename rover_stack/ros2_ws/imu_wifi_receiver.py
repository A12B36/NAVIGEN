import socket
import csv
import time

LAPTOP_PORT = 5005
OUTPUT_FILE = "modulino_wifi_test.csv"

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", LAPTOP_PORT))
sock.settimeout(2.0)

print(f"Listening for IMU data on UDP port {LAPTOP_PORT}...")
print(f"Saving to {OUTPUT_FILE}")

count = 0
last_report = time.monotonic()

with open(OUTPUT_FILE, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow([
        "host_receive_ns",
        "sample_id",
        "mcu_timestamp_us",
        "ax_g", "ay_g", "az_g",
        "gx_dps", "gy_dps", "gz_dps"
    ])

    file.flush()

    try:
        while True:
            try:
                data, address = sock.recvfrom(2048)
            except socket.timeout:
                continue

            receive_ns = time.monotonic_ns()
            message = data.decode("utf-8").strip()

            try:
                values = next(csv.reader([message]))

                if len(values) != 8:
                    continue

                writer.writerow([receive_ns] + values)
                count += 1

                if count % 100 == 0:
                    file.flush()
                    print(f"Received {count} samples from {address}")

            except (ValueError, csv.Error):
                print("Invalid packet:", message)

    except KeyboardInterrupt:
        print("\nRecording stopped.")

    finally:
        file.flush()
        sock.close()
        print(f"Total samples recorded: {count}")

