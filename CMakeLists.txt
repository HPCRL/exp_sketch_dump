cmake_minimum_required(VERSION 3.12)

project(tvm-dump LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CUDA_STANDARD 11)
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)
find_package(OpenMP REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}  ${CUDAPROBLEMSIZE} ${CUDATUNINGP} ${PROGFLAG} -march=native -fopenmp")
#-maxrregcount 128
set(CMAKE_CUDA_FLAGS "-O3 -res-usage -lineinfo  -Xcompiler  \"${CMAKE_CXX_FLAGS}\"")

# add_executable
add_executable(batch_Resnet10 Resnet10_all.cu main.cpp)
