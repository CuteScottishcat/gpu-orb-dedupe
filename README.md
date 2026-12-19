# GPU ORB Dedupe

CUDA-accelerated ORB feature extraction and verified duplicate detection for
main-product images. It is designed for pipelines where images are already
transferred for OCR: the GPU step runs after OCR and receives only SHA-256
image identifiers, so the same images are not uploaded a second time.

The project uses OpenCV's CUDA `cudafeatures2d` ORB implementation and adds:

- BFMatcher Hamming matching with a ratio test
- a small dependency-free RANSAC homography check
- homography alignment followed by a **CUDA CIEDE2000 over every valid pixel**
- optional foreground masks (`<sha>_mask.png`), warped and intersected with the
  image alignment; the IS-Net GPU mask generator is in [segmentation/](segmentation/README.md)
- batch `dedupe` and `bench` command-line modes with JSON output

## Benchmark

Measured on 2026-12-19 with:

- NVIDIA GTX 1660 6 GB
- CUDA 12.8
- OpenCV 4.11.0 + opencv_contrib 4.11.0, built for `sm_75`
- 9 images, 600 ORB features

| Path | Time |
| --- | ---: |
| C++ CPU ORB detection | 123.85 ms |
| CUDA ORB detection | 57.29 ms |
| End-to-end GPU dedupe process (9 images, full-res CIEDE2000) | 449.5 ms |
| End-to-end GPU dedupe process (14 images, full-res CIEDE2000) | 579.4 ms |
| 14-image foreground-masked dedupe endpoint | 871 ms |
| IS-Net GPU mask generation for 14 images | 2.148 s |

The same-machine CUDA detection speedup was **2.16x**. The end-to-end process
includes process startup, image loading, CUDA ORB, BFMatcher, RANSAC, CPU-side
homography warping, and GPU CIEDE2000 over all valid overlapping pixels.

On a 14-image real product set, the old 8x8 RGB gate dropped 8 images. The
full-resolution CIEDE2000 path dropped 4 images, all of which were
pixel-identical. The 4 images that the old gate incorrectly removed had mean
CIEDE2000 values of roughly 15-27 and were preserved by the new path.

With IS-Net foreground masks, the four identical pairs still dropped (mean
CIEDE2000 about 0.001), and the preserved color-variant pairs had foreground
mean values of roughly 9-14. The foreground-masked comparison used about
120k-157k pixels per 800x800 pair instead of 640k all-pixel pixels.

A reference CPU pipeline using Python/OpenCV measured roughly 919 ms detection
plus 173 ms for 36 pair matches. Different machines and measurement scope mean
this is an order-of-magnitude reference, not a controlled benchmark.

## How it works

1. Each input image is decoded and converted to grayscale.
2. A CUDA `cv::cuda::ORB` object extracts up to 600 keypoints and descriptors.
3. Candidate pairs are checked with:
   - Hamming distance and a `0.75` ratio test
   - at least 15 good matches
   - a 4-point RANSAC homography with 5 px reprojection error
   - at least 20 inliers and an inlier ratio of at least `0.50`
4. A structurally confirmed pair is aligned with its homography. If optional
   `<sha>_mask.png` files exist, both masks are aligned, intersected, erode by
   one pixel, and only foreground overlap is compared; otherwise all valid
   overlap is compared. Every selected pixel is scored with CIEDE2000 on the
   GPU.
5. The pair is treated as the same color only when both:
   - mean CIEDE2000 `<= 2.0`
   - p90 CIEDE2000 `<= 5.0`
6. Later duplicates are reported as dropped. The caller keeps at least three
   main images if the input already had at least three.

The thresholds can be overridden without rebuilding:

```text
ORB_DE2000_MEAN_TH=2.0
ORB_DE2000_P90_TH=5.0
```

There is no perceptual hash and no 8x8 color signature in this project.

## Build

### 1. Build OpenCV with CUDA and contrib

The main build requires OpenCV 4.11.0 and opencv_contrib 4.11.0. The exact
Windows configure, build, and install steps are in
[docs/build-opencv-cuda.md](docs/build-opencv-cuda.md).

The important CMake options are:

```text
WITH_CUDA=ON
CUDA_ARCH_BIN=7.5
OPENCV_EXTRA_MODULES_PATH=<opencv_contrib>/modules
BUILD_LIST=cudafeatures2d,cudafilters,cudawarping,cudaarithm,cudev,features2d,imgcodecs,imgproc,core
```

### 2. Build this project

```bash
cmake -S . -B build -DOpenCV_DIR=/path/to/opencv/install
cmake --build build --config Release
```

On Windows, use the matching configuration:

```powershell
cmake -S . -B build -DOpenCV_DIR=D:/opencv_cuda -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build --config Release
```

Make sure the installed OpenCV DLLs (for example `x64/vc17/bin`) and the CUDA
runtime DLL directory are on `PATH` before running the executable.

## Usage

### Benchmark

```bash
orb_gpu_dedupe bench <image_dir> [iterations]
```

`image_dir` is searched recursively for `.jpg` files by the current benchmark
code. The output prints CPU and CUDA detection times and the speedup.

### Deduplicate cached images

```bash
orb_gpu_dedupe dedupe <cache_dir> <sha256> [<sha256> ...]
```

The cache directory must contain one file per hash. The conventional filename
is:

```text
<cache_dir>/<sha256>.jpg
<cache_dir>/<sha256>_mask.png     # optional foreground mask
```

The command prints one JSON object:

```json
{
  "ok": true,
  "dropped": [
    {
      "drop": "lowercase-sha256",
      "mean": 0.0012,
      "p90": 0.125,
      "pixels": 640000
    }
  ]
}
```

The caller computes the image SHA-256 before OCR, caches the raw image under
that hash when it receives the OCR image, and passes the hash list after OCR.
The service compares the cached images and returns the dropped hashes.

## OCR handoff: one image transfer

A typical integration looks like this:

```text
listing/image pipeline
    |
    | 1. upload image once
    v
OCR worker / queue  ---- image bytes ---->  local SHA-256 cache
    |
    | 2. after OCR, send only SHA-256 list
    v
GPU ORB dedupe service  ----> duplicate decisions
    |
    | 3. remove duplicates client-side
    v
upload/listing step
```

This avoids a second image upload from the listing machine to the GPU machine.
The service endpoint, firewall rules, and retry/fallback behavior are
deployment details and are intentionally not part of this core repository.

## Limitations and notes

- ORB detection/description, IS-Net inference, and CIEDE2000 are on the GPU;
  BFMatcher, RANSAC, homography warping, and the IS-Net pre/post processing are
  CPU-side. The IS-Net pre/post steps are a small fraction of its ~122 ms GPU
  inference.
- CIEDE2000 covers all valid overlapping pixels when no mask exists. When
  foreground masks exist, only the warped/intersected/eroded foreground
  overlap is compared.
- The CLI loads images from a local cache. It is not an HTTP service by itself.
- The default color thresholds (`mean <= 2.0`, `p90 <= 5.0`) are starting
  values for near-duplicate product images. They should be calibrated on
  labelled same-color and color-variant pairs before production use.
- The project does not ship any product listings, cookies, client keys, private
  endpoints, or user images.

## License

MIT. See [LICENSE](LICENSE).
