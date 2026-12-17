#!/bin/bash
set -euo pipefail
host=${1:-unitree@192.168.123.14}
socket="${XDG_RUNTIME_DIR:-/tmp}/chefao-unitree-live"
ssh_args=(-T -o ServerAliveInterval=5)
if [[ -S "$socket" ]]; then ssh_args+=(-S "$socket"); fi
ssh "${ssh_args[@]}" "$host" 'cd ~/Chefao-nvidia && exec nano/epi-live models/epi.onnx /dev/v4l/by-id/usb-046d_Logitech_BRIO_82101157-video-index0' |
  gst-launch-1.0 -q fdsrc fd=0 ! jpegparse ! jpegdec ! videoconvert ! autovideosink sync=false
