# exp_sketch_dump

Minimal pipeline for generating and profiling CUDA kernels from TVM sketch descriptions.

## Quick Start

```bash
python measure_single_sketch.py 0  # Generate kernel and run script
bash run.sh                       # Run profiling
```

## Essential Files

- `README.md`: Documentation
- `sketch.json`: TVM sketch input
- `measure_single_sketch.py`: Main script
- `main.cpp`, `demo.cu`, `common.h`: Templates
