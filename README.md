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

## Git Upload

```bash
git init
git add README.md sketch.json measure_single_sketch.py main.cpp demo.cu common.h
git commit -m "first commit"
git branch -M main
git remote add origin git@github.com:HPCRL/exp_sketch_dump.git
git push -u origin main
```

## Dependencies

- Python 3, TVM, NumPy
- CUDA toolkit, CMake, ncu
