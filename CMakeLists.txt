cmake_minimum_required(VERSION 3.20)
project(gpu_orb_dedupe VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_executable(orb_gpu_dedupe src/orb_gpu_dedupe.cpp)
target_include_directories(orb_gpu_dedupe PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(orb_gpu_dedupe PRIVATE
    ${OpenCV_LIBS}
    CUDA::cudart
)

if(MSVC)
    target_compile_options(orb_gpu_dedupe PRIVATE /EHsc /O2)
endif()
