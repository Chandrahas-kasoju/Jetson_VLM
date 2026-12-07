# Jetson_VLM – Lying-down detection with a Vision Language Model

Part of **Tele**, the night-time patrolling robot developed at the University of Lübeck in the HospiBot project.

This repository runs on the robot's **NVIDIA Jetson Orin Nano**. A ROS 2 node receives the thermal image from the robot's head, asks the Vision Language Model **Moondream 2** whether it shows a person lying down, and alerts the staff through an **ntfy** push notification.

## How it works

1. The node subscribes to the thermal image topic `/hospibot/image_raw`, published by the head Raspberry Pi (repository `Head_docker`). At most one image per second is processed.
2. Moondream 2 (`vikhyatk/moondream2`, revision `2024-08-26`) answers two questions about the image:
   - *"Does this thermal image show a human being? …"* – if not, the result is `NO PERSON DETECTED`.
   - *"Is the person lying down? Answer exactly with YES or NO."* – result `LYING DOWN` or `NOT LYING DOWN`.
3. If a person is detected lying down in 2 consecutive processed images, the node
   - sends an urgent ntfy notification to the staff phones (at most one every 30 s),
   - sets the robot's LED strip to an alarm colour via `/led_color`.

### ROS 2 interface (`posture_detector_node_combined.py`)

| Direction | Topic | Type | Content |
|---|---|---|---|
| Subscribes | `/hospibot/image_raw` | `sensor_msgs/Image` | Thermal image from the head |
| Publishes | `~/posture_status` | `std_msgs/String` | `LYING DOWN`, `NOT LYING DOWN` or `NO PERSON DETECTED` |
| Publishes | `~/annotated_image` | `sensor_msgs/Image` | Image with the result drawn on it |
| Publishes | `/led_color` | `std_msgs/ColorRGBA` | LED colour for the body's LED strip |

## Files

| File | Purpose |
|---|---|
| `posture_detector_node_combined.py` | Node used on the robot (VLM check, LED colour, ntfy alert) |
| `posture_detector_node.py` | First version: VLM check and display only |
| `posture_detector_node_local.py` | Version for testing on a laptop (CUDA or CPU) |
| `Dockerfile.jetson` | Container: NVIDIA PyTorch for Jetson + ROS 2 Humble + Transformers |
| `docker-compose.yml` | Starts the container with GPU access and host networking |
| `deploy_to_jetson.sh` | Copies the files to the Jetson via SSH |
| `.env.example` | Template for the private settings |

## Requirements

- NVIDIA Jetson Orin Nano with JetPack (L4T), Docker and the NVIDIA container runtime
- Network connection to the robot's ROS 2 network (CycloneDDS, `ROS_DOMAIN_ID=0`)
- Internet access on first start to download the Moondream 2 model, and for ntfy notifications

## Setup

1. Create the private settings file:
   ```bash
   cp .env.example .env
   # edit .env and set NTFY_TOPIC to a private, hard-to-guess topic name
   ```
   Staff install the ntfy app on their phones and subscribe to the same topic.
2. Copy the files to the Jetson (SSH key login recommended):
   ```bash
   export JETSON_HOST=<jetson-ip>
   ./deploy_to_jetson.sh
   ```
3. On the Jetson, build and start the container:
   ```bash
   cd ~/VLM
   docker compose up --build
   ```

## Notes

- Processing one image takes about 1 second on the Jetson Orin Nano.
- This is a research prototype, not a medical device.

## Funding

This software was developed at the University of Lübeck within the project **HospiBot**, which is funded by the **Interreg Deutschland-Danmark** programme and co-funded by the **European Union**.
