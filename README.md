# NAVIGEN — Vision-Based Autonomous Rover

NAVIGEN is a robotics project focused on building a vision-based autonomous mobile rover using computer vision, visual-inertial odometry, mapping, path planning and ROS 2.

## Project Structure

- `calibration/` — Camera calibration assets
- `perception/` — Camera processing, object detection and depth estimation
- `localization/` — Visual odometry and localization
- `mapping/` — Mapping and local costmap experiments
- `planning/` — Local path planning
- `navigation/` — Navigation experiments and models
- `safety/` — Rover safety logic
- `dashboard/` — Dashboard interface
- `webots_worlds/` — Simulation environments
- `webots_controllers/` — Simulation controllers
- `ros2_ws/` — Main NAVIGEN ROS 2 workspace
- `rover_stack/` — Rover hardware, IMU and VIO integration

## Hardware and Software

- Ubuntu Linux
- ROS 2 Humble
- Python
- OpenCV
- PyTorch
- Ultralytics YOLO
- Camera and onboard IMU

## Navigation Design

The intended rover navigation system uses camera and IMU data. LiDAR and wheel encoders are not part of the intended design.

## Status

This repository contains project source code, experiments, ROS 2 packages, configuration files and a sample camera-IMU dataset. Setup instructions and reproducible installation scripts will be expanded as development progresses.
