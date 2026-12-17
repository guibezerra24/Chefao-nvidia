#!/bin/sh
set -eu
cd "$(dirname "$0")"
ort=onnxruntime-linux-aarch64-1.12.1
g++ -O3 -std=c++14 -I"$ort/include" -I/usr/local/include/opencv4 live.cpp -o epi-live \
    -L"$ort/lib" '-Wl,-rpath,$ORIGIN/onnxruntime-linux-aarch64-1.12.1/lib' \
    -lonnxruntime -L/usr/local/lib -lopencv_videoio -lopencv_imgcodecs -lopencv_imgproc -lopencv_core
