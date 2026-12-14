#!/usr/bin/env bash
# Build FP32 / FP16 / INT8 engines for one ONNX model and benchmark each one.
#   bash jetson/build_engines.sh models/yolo11s.onnx data/calib_images data/flight.mp4
set -euo pipefail
ONNX=${1:?onnx path}; CALIB=${2:-data/calib_images}; VIDEO=${3:-}
STEM=${ONNX%.onnx}
TRTEXEC=/usr/src/tensorrt/bin/trtexec

for P in fp32 fp16 int8; do
  python3 -m uavgeo.detection.build_engine "$ONNX" --precision $P --calib-dir "$CALIB" --out "${STEM}_${P}.engine"
  # GPU-only reference latency from trtexec (no pre/post, no copies with --noDataTransfers)
  $TRTEXEC --loadEngine="${STEM}_${P}.engine" --warmUp=2000 --iterations=500 --useSpinWait \
           --noDataTransfers --exportTimes="outputs/benchmark/trtexec_${P}.json" | tail -n 25
  if [ -n "$VIDEO" ]; then
    python3 scripts/benchmark_e2e.py --backend "${STEM}_${P}.engine" --video "$VIDEO" --tegrastats
  else
    python3 scripts/benchmark_e2e.py --backend "${STEM}_${P}.engine"
  fi
done
python3 scripts/plot_benchmark.py outputs/benchmark/latency_*.json
