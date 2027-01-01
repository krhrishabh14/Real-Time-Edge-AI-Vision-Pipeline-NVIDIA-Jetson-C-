# Edge Vision Pipeline for NVIDIA Jetson (C++)

A design for an object detection pipeline on Jetson using C++, CUDA and TensorRT with zero-copy buffers.

> **Status: design only.** This repository has no code yet. The sections below describe the planned design, not finished or measured work.

## Architecture

```text
+-----------------------------------------------------------------------------------+
|                                 NVIDIA Jetson Host                                |
|                                                                                   |
|  +--------------------+    Zero-Copy    +---------------------+                   |
|  |   V4L2 / OpenCV    | --------------->|   Unified Memory    |                   |
|  |  Camera Capture    |                 |   Pinned Buffers    |                   |
|  +--------------------+                 +----------+----------+                   |
|                                                    |                              |
|                                                    v                              |
|                                         +---------------------+                   |
|                                         |   CUDA Kernel Pre   |                   |
|                                         |  Normalize / NCHW   |                   |
|                                         +----------+----------+                   |
|                                                    |                              |
|                                                    v                              |
|                                         +---------------------+                   |
|                                         |   TensorRT Execution|                   |
|                                         |   Engine (FP16/INT8)|                   |
|                                         +----------+----------+                   |
|                                                    |                              |
|                                                    v                              |
|                                         +---------------------+                   |
|                                         | CUDA Post-Processing|                   |
|                                         |  NMS / Bounding Box |                   |
|                                         +---------------------+                   |
+-----------------------------------------------------------------------------------+

```

## Pipeline stages

1. **Zero-Copy Buffer Management**
* Uses `cudaHostAlloc` with the `cudaHostAllocMapped` flag to create shared physical memory accessible by both the ARM CPU and Maxwell/Ampere GPU, avoiding explicit `cudaMemcpy` calls.


2. **Parallel Preprocessing (CUDA Kernel)**
* Color-space conversion (YUV/BGR to RGB), fixed-point normalization (`[0.0, 1.0]`), and layout rearrangement (packed NHWC to planar NCHW format) executed directly on GPU CUDA streams.


3. **Optimized Inference (TensorRT Engine)**
* ONNX model parsed and compiled into an execution engine tuned specifically for Jetson Tensor Cores.
* Leverages FP16 mixed-precision and INT8 calibration to minimize memory bandwidth usage and boost TOPS performance.


4. **Accelerated Post-Processing**
* GPU-accelerated Non-Maximum Suppression (NMS) and object tracking filtering to decode tensor predictions in parallel.

## Next steps

- [ ] Run a YOLO model through TensorRT on one image
- [ ] Add camera capture and CUDA preprocessing
- [ ] Measure latency on a real Jetson and publish the real numbers

## Author

**Hrishabh Kumar** · [GitHub](https://github.com/krhrishabh14) · [LinkedIn](https://www.linkedin.com/in/hrishabh-kumar-01b941282)
