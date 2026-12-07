#!/bin/bash
# Copies this folder to the Jetson.
# Set JETSON_HOST (and optionally JETSON_USER) first, e.g.:
#   export JETSON_HOST=192.168.x.x
#   export JETSON_USER=hospibot
# Use SSH key login (ssh-copy-id) instead of storing a password here.
set -e
: "${JETSON_HOST:?Set JETSON_HOST to the Jetson's IP address}"
JETSON_USER="${JETSON_USER:-hospibot}"
echo "Deploying to ${JETSON_USER}@${JETSON_HOST}..."
ssh "${JETSON_USER}@${JETSON_HOST}" "mkdir -p ~/VLM"
scp -r posture_detector_node*.py Dockerfile.jetson docker-compose.yml .env "${JETSON_USER}@${JETSON_HOST}:~/VLM/"
echo "Done! The files have been copied to ~/VLM on the Jetson."
