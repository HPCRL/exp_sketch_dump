#!/usr/bin/env python3
"""
Single Sketch Processor

This script processes a single sketch from sketch.json and generates:
1. kernel.cuh - CUDA kernel header file
2. run.sh - Execution script with ncu command

Usage: python measure_single_sketch.py [line_number]
"""

import os
import subprocess
import json
import numpy as np
import tvm
from tvm import te, auto_scheduler, topi
from tvm.auto_scheduler.measure_record import load_record_from_string
import sys

def extract_values_from_json(line):
    """Extract convolution parameters from sketch line"""
    data = json.loads(line)
    value_str = data['i'][0][0]
    value_list = json.loads(value_str)
    pz = value_list[1:]
    return pz

@auto_scheduler.register_workload
def conv2d(N, H, W, CO, CI, KH, KW, stride, padding):
    data = te.placeholder((N, CI, H, W), name="data")
    kernel = te.placeholder((CO, CI, KH, KW), name="kernel")
    conv = topi.nn.conv2d_nchw(data, kernel, stride, padding, dilation=1, out_dtype="float32")
    return [data, kernel, conv]

class RecordProcessor:
    IDX_NODE_NAME = 0
    IDX_STAGE = 1
    IDX_ITER = 2
    IDX_LOOP_EXTENT = 3
    IDX_LENGTHS = 4
    IDX_INNER_TO_OUTER = 5
    IDX_TASK = 0
    IDX_STATE = 1
    IDX_TB = 2
    LENGTH_PAR_DIM = 4
    LENGTH_REDUC = 2

    def __init__(self, record):
        self.record = record
        self.json_str = json.loads(record)

def get_grid_block_dims(line):
    """Extract grid and block dimensions from sketch"""
    processor = RecordProcessor(line)
    grid = 1
    block = 1
    for each in processor.json_str['i'][processor.IDX_STATE][1]:
        if each[processor.IDX_NODE_NAME] == "SP" and len(each[processor.IDX_LENGTHS]) == 4:
            dim_len = each[processor.IDX_LOOP_EXTENT]
            tile_list = each[processor.IDX_LENGTHS]
            grid *= dim_len / np.prod(tile_list)
            block *= tile_list[1]
    return int(grid), int(block)

def process_single_sketch(line_number=0):
    """Process a single sketch line and generate kernel.cuh and run.sh"""

    # Read sketch file
    with open("sketch.json", "r") as f:
        lines = f.readlines()

    if line_number >= len(lines):
        print(f"Error: Line number {line_number} exceeds total lines {len(lines)}")
        return False

    line = lines[line_number].strip()
    print(f"Processing sketch line {line_number}: {line[:100]}...")

    # Extract parameters
    N, H, W, CO, CI, KH, KW, strides, padding = extract_values_from_json(line)
    print(f"Parameters: N={N}, H={H}, W={W}, CO={CO}, CI={CI}, KH={KH}, KW={KW}, strides={strides}, padding={padding}")

    # Setup TVM
    target = tvm.target.Target("cuda")

    # Create task and schedule
    task = auto_scheduler.SearchTask(
        func=conv2d, args=(N, H, W, CO, CI, KH, KW, strides, padding), target=target
    )

    inp, _ = load_record_from_string(line)
    sch, args = task.compute_dag.apply_steps_from_state(
        inp.state, task.layout_rewrite_option
    )

    # Verify GPU code
    ir_module = tvm.lower(sch, args)
    primfunc = ir_module["main"]
    from tvm.tir.analysis import verify_gpu_code
    valid = verify_gpu_code(primfunc, {"max_shared_memory_per_block": 48*1024, "max_threads_per_block": 1024})
    print(f"GPU code valid: {valid}")

    if not valid:
        print("Warning: Invalid GPU code, but continuing...")

    # Build and extract CUDA source
    func = tvm.build(sch, args, target)
    str_source = func.imported_modules[0].get_source()

    # Process source code
    str_source = str_source[str_source.find("extern"):]
    str_source = str_source.replace("default_function_kernel", "default_function_kernel0")

    # Headers
    str_headers = '''
#include <cassert>
#include <stdlib.h>
#include <cuda.h>
#include "common.h"
'''

    # Write kernel.cuh
    with open("kernel.cuh", "w") as f:
        f.write(str_headers)
        f.write(str_source)

    print("Generated kernel.cuh")

    # Get grid/block dimensions
    grid, block = get_grid_block_dims(line)
    print(f"Grid: {grid}, Block: {block}")

    if grid <= 0 or block <= 0:
        print(f"Warning: Invalid grid={grid}, block={block}, using defaults")
        grid, block = 1, 256

    # Generate run.sh
    run_script = f"""#!/bin/bash
# Auto-generated run script for sketch line {line_number}
# Parameters: N={N} H={H} W={W} CO={CO} CI={CI} KH={KH} KW={KW} stride_h={strides[0]} stride_w={strides[1]} pad_h={padding[0]} pad_w={padding[1]}

echo "Running NCU profiling for sketch line {line_number}..."
echo "Parameters: N={N} H={H} W={W} CO={CO} CI={CI} KH={KH} KW={KW}"

# Build executable
mkdir -p build
cd build
cmake ..
make -j

# Run with NCU
ncu --target-processes all \\
    --metrics gpu__time_duration.sum \\
    --details-all \\
    --csv \\
    ./batch_Resnet10 \\
    {N} {H} {W} {CO} {CI} {KH} {KW} {strides[0]} {padding[0]}

cd ..
echo "Profiling completed. Check nv.out.csv for results."
"""

    with open("run.sh", "w") as f:
        f.write(run_script)

    # Make run.sh executable
    os.chmod("run.sh", 0o755)

    print("Generated run.sh")

    # Also generate a simple test script that just runs the command
    simple_run = f"ncu --target-processes all --metrics gpu__time_duration.sum --details-all --csv ./build/batch_Resnet10 {N} {H} {W} {CO} {CI} {KH} {KW} {strides[0]} {padding[0]}"
    with open("run_simple.sh", "w") as f:
        f.write(f"#!/bin/bash\n{simple_run}\n")

    os.chmod("run_simple.sh", 0o755)

    print("Generated run_simple.sh")
    print(f"Success! Processed sketch line {line_number}")
    print(f"Kernel saved to: kernel.cuh")
    print(f"Run script saved to: run.sh")
    print(f"Simple run command: {simple_run}")

    return True

if __name__ == "__main__":
    line_number = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    success = process_single_sketch(line_number)
