# Notes for the written report

Skeleton + talking points. Numbers are NOT filled in on purpose: run the benchmark on Colab, then take them from
`results/plots/summary.md` and the figures. Replace every `[...]`.

## 1. Introduction
Image filters are a textbook data-parallel problem: every output pixel is computed independently from a small
neighbourhood of input pixels. That maps naturally onto a GPU, which runs thousands of threads at once.
We implement three filters (grayscale, 3x3 Gaussian blur, Sobel edge detection) sequentially on the CPU and in
CUDA, and measure how much faster the GPU is for different image sizes and batch sizes.

## 2. Implementation
* **Grayscale** `gray = 0.299 R + 0.587 G + 0.114 B` (integer form). Reads 3 bytes, writes 1 byte per pixel.
* **Blur** 3x3 kernel `[1 2 1; 2 4 2; 1 2 1] / 16`. Reads 9 pixels per output pixel.
* **Sobel** `edge = min(|Gx| + |Gy|, 255)` with the two 3x3 Sobel kernels. Reads 8 pixels per output pixel.
* **GPU mapping:** one thread per output pixel, 16x16 thread blocks, 2D grid of `ceil(w/16) x ceil(h/16)` blocks.
  Extra threads at the right/bottom edge return immediately.
* **Borders:** out-of-image neighbours use the nearest edge pixel (clamp), identically on CPU and GPU.
* **Correctness:** all maths is integer, so the GPU result is compared to the CPU result and must differ by exactly 0
  (`max_diff` column). Tested on odd sizes (1x1, 17x17, 100x77, ...) as well as the benchmark sizes.
* **Optimisation (shared memory Sobel):** in the plain kernel each input pixel is read from global memory by up to 8
  different threads. In the optimised kernel a block first copies an 18x18 tile (16x16 + 1-pixel halo) into shared memory,
  synchronises with `__syncthreads()`, and then reads all neighbours from the tile.

## 3. Experimental setup
* Hardware: [GPU name from the CSV, e.g. Tesla T4], [CPU model - run `!lscpu | grep "Model name"` in Colab], CUDA [version from `!nvcc --version`].
* Image sizes: 256, 512, 1024, 2048, 4096 (square). Batch sizes: 1, 10, 50, 100.
* Test image: synthetic (gradients, checkerboard, disc, noise) so the benchmark needs no image files and is repeatable.
* Timing: GPU with CUDA events, split into copy to GPU / kernel / copy back. CPU with `std::chrono`.
  Each point is the **median of 5 trials** after one warm-up run (the first CUDA call is always slow).
* CPU baseline: single thread, compiled with `-O2`. For big batches the CPU is timed on at most 3 images and scaled.
* "Kernel-only speedup" = CPU time / GPU kernel time. "Full-run speedup" = CPU time / (copy in + kernel + copy out).

## 4. Results (paste from `summary.md`, use the four figures)
* Fig 1: speedup vs image size. Fig 2: speedup vs batch size. Fig 3: where GPU time goes. Fig 4: shared vs plain Sobel.
* Table: per-image CPU time, GPU time, kernel time and both speedups.

## 5. Discussion - points to make (check each against YOUR numbers)
1. **Kernel-only vs full-run speedup.** The kernel alone is usually tens of times faster than the CPU, but the full run
   is much smaller because the image has to travel over PCIe to the GPU and back. Say how big the gap is: [x] vs [y].
2. **Transfers dominate.** Fig 3 shows the share of time in copies. These filters do very little arithmetic per byte
   (low arithmetic intensity), so they are *memory/transfer bound*, not compute bound. Quote the % from `summary.md`.
3. **Grayscale gains the least** in the full run: it is the cheapest computation but moves 3 bytes in per pixel, so the copy cost
   is the largest part. Blur and Sobel do more work per pixel and gain more.
4. **Effect of image size.** Small images do not keep the GPU busy and fixed overheads (launch, copy start-up) matter more;
   speedup grows with size and then flattens. [Describe where it flattens in your Fig 1.]
5. **Effect of batch size.** Each image is processed separately, with its own copies, and GPU buffers are reused, so
   speedup is roughly constant in the batch size. Batching here shows throughput, not extra speedup.
   (Overlapping copies and kernels with CUDA streams would be the next improvement - mention as future work.)
6. **Shared memory.** Compare `sobel` and `sobel (shared mem)` in Fig 4. Report the ratio honestly: modern GPUs cache global
   reads in L1/L2 automatically, so the gain can be small or even negative. Either result is a valid finding;
   explain it with the halo loading cost (324 loads for 256 pixels) versus the cache.
7. **Correctness.** `max_diff = 0` everywhere: integer arithmetic and identical border handling give bit-identical results.

## 6. Limitations / future work
* CPU baseline is single-threaded; an OpenMP/SIMD CPU version would narrow the gap.
* Pageable host memory is used for copies; pinned memory and streams would speed up transfers.
* Synthetic input only in the benchmark; `./imgproc demo` also runs on real photos.
* Only a 3x3 blur; a separable or larger blur would change the compute/memory balance.
