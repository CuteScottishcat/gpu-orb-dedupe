#pragma once

struct GpuDe2000Stats {
    float mean = 0.0f;
    float p90 = 0.0f;
    unsigned int pixels = 0;
};

// RGB/BGR pixel arrays are 8-bit, width*height*3 bytes. mask is one byte per
// pixel (non-zero = compare). The caller supplies the alignment; both arrays
// must already be in the same coordinate frame and have the same dimensions.
// Returns 0 on success and writes a short error message otherwise.
int gpu_de2000_stats(const unsigned char* a_bgr,
                     const unsigned char* b_bgr,
                     const unsigned char* mask,
                     int width,
                     int height,
                     GpuDe2000Stats* out,
                     char* err,
                     int err_len);
