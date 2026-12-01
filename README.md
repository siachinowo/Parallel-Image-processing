# GPU-Accelerated Image Processing with CUDA

Grayscale, 3x3 Gaussian blur and Sobel edge detection, each written twice:

* a plain **sequential C++** version (the baseline and the "correct answer"), and
* a **CUDA** version where one GPU thread computes one output pixel.

Sobel also has a second GPU kernel that uses **shared memory** (the optimisation).
A benchmark times CPU vs GPU for different image sizes and batch sizes and `scripts/plot.py` turns the results into figures.

## Run it (Google Colab, no local GPU needed)

1. Zip this folder as `pdc-image-processing.zip`.
2. Open `colab/run_on_colab.ipynb` in Colab, set *Runtime -> Change runtime type -> T4 GPU*.
3. Run the cells top to bottom (the demo cell asks you to upload your own photo). At the end you download `results.zip` (CSV + figures + summary table).

## Run it (any machine with an NVIDIA GPU and CUDA installed)

```bash
make                       # builds ./imgproc   (make ARCH=sm_75 if -arch=native is rejected)
./imgproc demo photo.jpg   # YOUR image (or a whole folder of images): gray, blur, sobel -> results/demo/
./imgproc demo             # no file given: uses a built-in test picture (gradients, checkerboard, circle)
./imgproc bench --quick    # small benchmark, a few seconds
./imgproc bench            # full benchmark -> results/benchmark.csv
python3 scripts/plot.py    # figures + summary.md in results/plots/   (needs pandas, matplotlib)
```

## What is where

| File | What it does |
|---|---|
| `src/filters.h` | The interface: filter list, CPU functions, GPU function, timers. Read this first. |
| `src/cpu_filters.cpp` | Sequential versions of all filters (~50 lines). |
| `src/gpu_filters.cu` | **All CUDA code**: the 4 kernels + copy/timing code. |
| `src/image.h`, `src/image.cpp` | Load/save PNG/JPG, test-image generator, compare two buffers. |
| `src/main.cpp` | Command line: `demo` and `bench`. No CUDA in here. |
| `scripts/plot.py` | CSV -> 4 figures + `summary.md`. |
| `colab/run_on_colab.ipynb` | One-click run on Colab. |
| `docs/REPORT_NOTES.md` | Method description and discussion points for the written report. |
| `third_party/` | `stb_image.h`, `stb_image_write.h` (image reading/writing, public domain). |

## How it works (short version)

* **One thread = one pixel.** Threads form 16x16 blocks, blocks form a 2D grid that covers the image.
* **Integer maths + clamped borders** in both CPU and GPU, so the GPU output must be *exactly* equal to the CPU output. Every run checks this and prints/records `max_diff` (should always be 0).
* **Blur and Sobel take a grayscale image**, so the pipeline is: RGB -> gray -> blur / sobel.
* **Timing:** the GPU is timed with CUDA events, split into *copy to GPU*, *kernel*, *copy back*. "Full run" = all three; "kernel only" = just the computation.
* **Batch** = the same image processed N times in a row (each with its own copy in and out). GPU buffers are allocated once and reused. To keep the benchmark quick, the CPU is timed on at most 3 images and scaled up (CPU time is linear in the number of images).
* **Median of several trials** is reported, so one slow outlier run does not distort the numbers.
* The CPU baseline is compiled with `-O2`, single thread. It is a fair baseline but not the fastest possible CPU code (no SIMD/OpenMP); say so in your report.

## Troubleshooting

| Problem | Fix |
|---|---|
| `nvcc: command not found` | Not on a GPU runtime / CUDA not installed. On Colab: Runtime -> Change runtime type -> GPU. |
| `nvcc fatal: Unsupported gpu architecture 'compute_native'` | `make ARCH=sm_75` (T4). Other GPUs: V100 `sm_70`, A100 `sm_80`, L4 `sm_89`. |
| `no kernel image is available for execution` | Built for the wrong GPU. `make clean && make ARCH=sm_XX` with your GPU's number. |
| `max_diff` is not 0 | A bug: CPU and GPU formulas must match exactly. Fix before using the timings. |
