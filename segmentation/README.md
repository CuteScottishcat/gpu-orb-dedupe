# Foreground segmentation (IS-Net)

`isnet_segmenter.py` produces a foreground mask with the IS-Net general-use
ONNX model. The ONNX session uses ONNX Runtime's CUDA execution provider; the
output mask is saved next to the image cache as:

```text
<cache_dir>/<sha256>_mask.png
```

The C++ color verification step loads this file if present. It warps the mask
with the ORB homography, intersects both masks, erodes the boundary by one
pixel, and runs CIEDE2000 only on the foreground overlap. If the mask file is
missing, it falls back to all valid overlapping pixels.

## Model

- Model: `isnet-general-use` (IS-Net / DIS), Apache-2.0.
- Source: https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx
- MD5: `fc16ebd8b0c10d971d3513d564d01e29`
- Local path is passed through `ISNET_MODEL`; weights are not stored in this
  repository.

The IS-Net implementation used here follows the rembg preparation:
RGB, 1024x1024, mean `(0.5, 0.5, 0.5)`, std `(1.0, 1.0, 1.0)`, then min-max
normalization of the first output and resizing back to the original size.

## Timing

Measured on the GTX 1660 system while the OCR worker was resident:

- Model load: `0.355 s`
- 14 images end-to-end mask generation: `2.148 s` (~153 ms/image)
- Steady-state single-image inference: ~`0.122 s`
- GPU memory after both OCR and segmentation models were loaded:
  `3080 MiB free`

Pre/post processing is currently CPU-side (OpenCV). Model inference is on
CUDA; writing all resize/normalize/min-max/resize steps as custom CUDA kernels
would save only a small amount relative to the 122 ms model inference and is a
future optimization.
