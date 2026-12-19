cmake_minimum_required(VERSION 3.20)
project(gpu_orb_dedupe VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "CUDA architectures for the target GPU(s)")
endif()

find_package(OpenCV REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_executable(orb_gpu_dedupe
    src/orb_gpu_dedupe.cpp
    src/de2000.cu
)
target_include_directories(orb_gpu_dedupe PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(orb_gpu_dedupe PRIVATE
    ${OpenCV_LIBS}
    CUDA::cudart
)

if(MSVC)
    target_compile_options(orb_gpu_dedupe PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/EHsc /O2>
    )
endif()
