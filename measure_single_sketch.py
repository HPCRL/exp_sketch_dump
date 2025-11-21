import numpy as np
import tvm
from tvm import te, auto_scheduler, topi
from tvm.auto_scheduler.measure_record import load_record_from_string
import json
from tvm import te
from tvm import topi
import tvm.testing
import tvm.topi.testing
import os

def get_verify_pass(valid, **kwargs):
    print(kwargs)
    def _fverify(f, *_):
        print(f)
        valid[0] = tvm.tir.analysis.verify_gpu_code(f, kwargs)
        return f

    return tvm.tir.transform.prim_func_pass(_fverify, opt_level=0)

def extract_values_from_json(line):
    # print(f"line: {line}")
    data = json.loads(line)
    value_str = data['i'][0][0]
    value_list = json.loads(value_str)
    pz = value_list[1:]
    # print(f"pz: {pz}")
    return pz

@auto_scheduler.register_workload
def conv2d(N, H, W, CO, CI, KH, KW, stride, padding):
    data = te.placeholder((N, CI, H, W), name="data")
    kernel = te.placeholder((CO, CI, KH, KW), name="kernel")
    conv = topi.nn.conv2d_nchw(data, kernel, stride, padding, dilation=1, out_dtype="float32")
    return [data, kernel, conv]

target = tvm.target.Target("cuda")

# change if we need some line num and file name
log_file = "sketch.json"
line_num = []

old_log = open(log_file, "r")
all_config = old_log.readlines()

# df = pandas.read_csv("extract_tiling_cuda_testCase_8_matmul_M224_N224_K224.csv")
line_num = list(range(0, len(all_config)))

subset_confg=[]
# print("selected line number in json : ", line_num)

# subset_confg = []
if (len(line_num) == 0):
    subset_confg = all_config
else:
    for i in line_num:
        subset_confg.append(all_config[i])

str_headers = '''
#include <cassert>
#include <stdlib.h>
#include <cuda.h>

'''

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

file_path = "demo.cu"
# copy to Resnet10_all.cu
with open(file_path, "r") as f:
    lines = f.readlines()
    with open("Resnet10_all.cu", "w") as f2:
        f2.writelines(lines)

for idx, line in enumerate(subset_confg):
    N, H, W, CO, CI, KH, KW, strides, padding = extract_values_from_json(line)
    task = auto_scheduler.SearchTask(
        func=conv2d, args=(N, H, W, CO, CI, KH, KW, strides, padding), target=target
    )
    
    # print("======> ", line_num[idx], "  ", line, flush=True)
    # print("-------------------- # {} ------------------------------------- ".format(idx), flush=True)

    
    # tmp_file = open("profiling_tmp.json", "w")
    # tmp_file.write(line)
    # tmp_file.flush()
    inp, _ = load_record_from_string(line)
    # task.get_measure_state(tmp_file.name)
    sch, args = task.compute_dag.apply_steps_from_state(
            inp.state, task.layout_rewrite_option
        )
    # new_state = task.compute_dag.infer_bound_from_state(inp.state)
    # print("new_state: ", new_state)
    
    # features = auto_scheduler.feature.get_per_store_features_from_states([inp.state], task)
    # print("features: ", features)
    
    ir_module = tvm.lower(sch, args)
    # print("IR Module: ", ir_module)
    primfunc = ir_module["main"]
    # print("PrimFunc: ", primfunc)
    from tvm.tir.analysis import verify_gpu_code
    valid = verify_gpu_code(primfunc, {"max_shared_memory_per_block": 48*1024, "max_threads_per_block": 1024})
    print("valid: ", valid)
    
    func = tvm.build(sch, args, target)
    str_source = func.imported_modules[0].get_source()
    print("source code: ", str_source)
    
    # cut the string, start from the first extern
    str_source = str_source[str_source.find("extern"):]
    # replace "default_function_kernel0" with "default_function_kernel{idx}"
    str_source = str_source.replace("default_function_kernel", f"default_function_kernel{idx}")
    
    # print("source code: \n", str_source)
    
    # dump to file kernel+idx.cuh
    with open(f"kernel{idx}.cuh", "w") as f:
        f.write(str_headers)
        f.write(str_source)
        
    # get parallel dimension tile list from the line
    processor = RecordProcessor(line)
    grid = 1
    block = 1
    for each in processor.json_str['i'][processor.IDX_STATE][1]:
        if each[processor.IDX_NODE_NAME] == "SP" and len(each[processor.IDX_LENGTHS]) == 4:

            dim_len = each[processor.IDX_LOOP_EXTENT]
            tile_list = each[processor.IDX_LENGTHS]
            # print("tile_list: ", tile_list)
            # print("dim_len: ", dim_len)
            
            grid *= dim_len/np.prod(tile_list)
            block *= tile_list[1]

    if grid <= 0 or block <= 0:
        print(f"Warning: Invalid grid={grid}, block={block}, using defaults")
        grid, block = 1, 256

    # Generate run.sh
    run_script = f"""#!/bin/bash
# Auto-generated run script for sketch line {idx}
# Parameters: N={N} H={H} W={W} CO={CO} CI={CI} KH={KH} KW={KW} stride_h={strides[0]} stride_w={strides[1]} pad_h={padding[0]} pad_w={padding[1]}

echo "Running NCU profiling for sketch line {idx}..."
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
"""

    with open("run.sh", "w") as f:
        f.write(run_script)

    # Make run.sh executable
    os.chmod("run.sh", 0o755)

    print("Generated run.sh")

    print(f"Run script saved to: run.sh")
    
    output_path = "Resnet10_all.cu"
    with open(output_path, "r") as f:
        lines = f.readlines()

    new_lines = []
    for line in lines:
        new_lines.append(line)
        if "// insert headers here" in line:
            # insert #include "kernel{idx}.cuh"
            new_lines.append(f"#include \"kernel{idx}.cuh\"\n")

        if "// insert kernel call here" in line:
            # insert dim3 size_grid_{idx} 和 dim3 size_block_{idx}
            new_lines.append(f"dim3 size_grid_{idx}({int(grid)},1,1);\n")
            new_lines.append(f"dim3 size_block_{idx}({block},1,1);\n")

            new_lines.append(f"default_function_kernel{idx} <<< size_grid_{idx}, size_block_{idx} >>>(dev_Input, dev_Kernel, dev_Output);\n")

    with open(output_path, "w") as f:
        f.writelines(new_lines)
