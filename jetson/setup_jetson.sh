#!/usr/bin/env bash
# Jetson Orin (JetPack 6.x) setup for benchmarking. TensorRT and CUDA come with JetPack.
set -euo pipefail
sudo nvpmodel -m 0          # MAXN power mode (check `nvpmodel -q`; mode ids differ per module)
sudo jetson_clocks          # lock clocks at max -> repeatable latency numbers
python3 -m pip install --upgrade pip
python3 -m pip install numpy scipy matplotlib pycuda
# opencv: use the JetPack build (python3-opencv) rather than the pip wheel
python3 -c "import tensorrt, cv2; print('TensorRT', tensorrt.__version__, 'OpenCV', cv2.__version__)"
