# Building OpenCV with CUDA and contrib

These are the steps used to produce the CUDA build that this project links
against. The tested combination was OpenCV 4.11.0, opencv_contrib 4.11.0,
CUDA 12.8, Visual Studio 2022 Build Tools, and an NVIDIA GTX 1660 (`sm_75`).

## Prerequisites

- Visual Studio 2022 Build Tools with the C++ workload
- CUDA Toolkit with `nvcc` and `cudart`
- CMake and Ninja (the Visual Studio Build Tools bundle includes both)
- OpenCV 4.11.0 source
- opencv_contrib 4.11.0 source

For other GPUs, replace `75` in `CUDA_ARCH_BIN` with the target compute
capability, for example `86` for sm_86.

## Configure

Run the following from an x64 Visual Studio developer shell. Adjust the three
paths at the top; the rest can be copied as-is.

```powershell
$src     = "C:\dev\opencv-4.11.0"
$contrib = "C:\dev\opencv_contrib-4.11.0\modules"
$build   = "C:\dev\opencv_cuda_build"
$install = "C:\dev\opencv_cuda"

cmake -S $src -B $build -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CUDA_COMPILER="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe" `
  -DOPENCV_EXTRA_MODULES_PATH="$contrib" `
  -DWITH_CUDA=ON `
  -DCUDA_ARCH_BIN=7.5 `
  -DCUDA_ARCH_PTX= `
  -DWITH_CUDNN=OFF `
  -DWITH_CUFFT=OFF `
  -DWITH_CUBLAS=ON `
  -DWITH_NVCUVID=OFF `
  -DWITH_FFMPEG=OFF `
  -DWITH_OPENCL=OFF `
  -DWITH_IPP=OFF `
  -DBUILD_LIST=cudafeatures2d,cudafilters,cudawarping,cudaarithm,cudev,features2d,imgcodecs,imgproc,core `
  -DBUILD_opencv_python2=OFF `
  -DBUILD_opencv_python3=OFF `
  -DBUILD_JAVA=OFF `
  -DBUILD_TESTS=OFF `
  -DBUILD_PERF_TESTS=OFF `
  -DBUILD_EXAMPLES=OFF `
  -DBUILD_opencv_apps=OFF `
  -DBUILD_SHARED_LIBS=ON `
  -DCMAKE_INSTALL_PREFIX="$install"
```

`cudev` must be present in `BUILD_LIST`; OpenCV's CUDA core configure fails
without the contrib `cudev` module. `cudafeatures2d` depends on
`cudafilters` and `cudawarping`.

The CUDA ORB implementation lives in contrib's `cudafeatures2d` module. No
Python bindings, Java bindings, or tests are needed for the command-line tool.

## Build and install

```powershell
cmake --build $build --config Release --target install -- -j 4
```

Use a modest parallel job count on a memory-constrained workstation. With a
16 GB machine, 20 parallel jobs caused MSVC `C1060` out-of-memory failures and
missing `mspdbcore.dll`/`c2.dll` errors; `-j 4` completed the build reliably.

The install prefix contains a layout like:

```text
<install>/
  include/opencv2/...
  x64/vc17/bin/opencv_core4110.dll
  x64/vc17/bin/opencv_cudafeatures2d4110.dll
  x64/vc17/bin/opencv_cudaarithm4110.dll
  x64/vc17/lib/opencv_core4110.lib
  x64/vc17/lib/opencv_cudafeatures2d4110.lib
```

The `x64/vc17/bin` directory and the CUDA runtime `bin` directory must be on
`PATH` when running `orb_gpu_dedupe.exe`.

## Build this project

```powershell
cmake -S . -B build -DOpenCV_DIR="C:\dev\opencv_cuda"
cmake --build build --config Release
```

If your OpenCV install uses a different generator, pass `-G` and
`-DCMAKE_MAKE_PROGRAM` to the project configure in the same way.
