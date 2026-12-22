# Experiment 5: Implementing Neural Network Layers Using CUDA

## 1. Overview

This experiment focuses on implementing basic neural network operations directly using CUDA C++ without depending on external deep learning frameworks.

Three custom GPU kernels are developed:

- **Matrix Multiplication with Bias** – `matrixMulBiasKernel`
- **ReLU Activation** – `reluKernel`
- **Sigmoid Activation** – `sigmoidKernel`

These kernels are integrated into a two-layer feed-forward neural network with dimensions:

`256 × 128 → 64 → 10`

The implementation is evaluated using an NVIDIA GeForce RTX 5060 Ti GPU and compared against a single-threaded CPU C++ implementation. Both GPU kernel execution time and complete inference time, including memory transfers, are measured over 20 timed passes.

## 2. Experiment Objectives

- Develop custom CUDA kernels for matrix multiplication, ReLU, and Sigmoid.
- Understand CUDA thread indexing, grids, and thread blocks.
- Implement a complete two-layer neural network forward pass.
- Compare CPU execution time with GPU execution time.
- Measure kernel-only latency separately from end-to-end latency.
- Verify GPU calculations against CPU reference outputs.
- Analyze the performance impact of PCIe memory transfers.

## 3. CUDA Kernel Implementation

### 3.1 Matrix Multiplication with Bias

The first kernel performs matrix multiplication and adds a bias value to every output column.

For input matrix \(A\), weight matrix \(B\), and bias vector \(b\), the output is:

\[
C_{ij}=\sum_{k=0}^{K-1}A_{ik}B_{kj}+b_j
\]

Each CUDA thread calculates one output element using its global row and column indices.

```cpp
__global__ void matrixMulBiasKernel(
    const float* A, const float* B,
    const float* bias, float* C,
    int M, int N, int K) {

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;

        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }

        C[row * N + col] = sum + bias[col];
    }
}
```

### 3.2 ReLU Activation

ReLU converts negative values to zero while keeping positive values unchanged.

\[
ReLU(x)=\max(0,x)
\]

```cpp
__global__ void reluKernel(float* values, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < count) {
        values[idx] = fmaxf(0.0f, values[idx]);
    }
}
```

### 3.3 Sigmoid Activation

The Sigmoid function maps input values into the range between 0 and 1.

\[
\sigma(x)=\frac{1}{1+e^{-x}}
\]

```cpp
__global__ void sigmoidKernel(float* values, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < count) {
        values[idx] = 1.0f / (1.0f + expf(-values[idx]));
    }
}
```

## 4. Neural Network Architecture

The network consists of an input layer, one hidden layer, and an output layer.

| Tensor | Dimensions | Elements | Purpose |
|---|---:|---:|---|
| Input X | 256 × 128 | 32,768 | Input feature batch |
| Weights W1 | 128 × 64 | 8,192 | Input-to-hidden weights |
| Bias b1 | 64 | 64 | Hidden layer bias |
| Hidden output Z1, A1 | 256 × 64 | 16,384 | Hidden layer activations |
| Weights W2 | 64 × 10 | 640 | Hidden-to-output weights |
| Bias b2 | 10 | 10 | Output layer bias |
| Final output Z2, Y | 256 × 10 | 2,560 | Final Sigmoid outputs |

All tensors use Float32 representation.

### Deterministic Initialization

The input values, weights, and biases are initialized using deterministic mathematical expressions. This ensures that the CPU and GPU implementations process identical data.

\[
X[i]=0.5\sin(0.013i)
\]

\[
W_1[i]=0.08\cos(0.017i)
\]

\[
b_1[i]=0.01(i\bmod 7)
\]

\[
W_2[i]=0.10\sin(0.019i)
\]

\[
b_2[i]=0.02(i\bmod 5)
\]

## 5. Repository Structure

```text
Experiment_5/
│
├── docs/
│   └── Exp_5_Neural_Network_Layers_in_CUDA.pdf
│
├── images/
│   ├── 01_nvidia_smi_environment.jpg
│   ├── 02_vcvarsall_and_nvcc_compilation.jpg
│   ├── 03_neural_network_execution_output.jpg
│   ├── performance_comparison_dashboard.png
│   ├── execution_time_comparison.png
│   └── speedup_analysis.png
│
├── scripts/
│   └── generate_charts.py
│
├── src/
│   ├── Makefile
│   └── neural_network.cu
│
├── .gitignore
└── README.md
```

### Description of Important Files

| File | Description |
|---|---|
| `src/neural_network.cu` | Contains CUDA kernels, CPU reference, unit tests, and benchmark implementation |
| `src/Makefile` | Compilation configuration using NVCC |
| `scripts/generate_charts.py` | Generates performance and speedup charts |
| `docs/Exp_5_Neural_Network_Layers_in_CUDA.pdf` | Experiment documentation and lab specification |

## 6. Build and Execution

### 6.1 GPU Environment Verification

The GPU environment was checked using `nvidia-smi`.

The system reported:

- GPU: NVIDIA GeForce RTX 5060 Ti
- VRAM: 16,311 MiB
- Driver Version: 610.88
- CUDA UMD Version: 13.3

### 6.2 CUDA Compilation

The Visual Studio 2026 x64 Developer environment was initialized using `vcvarsall.bat x64`.

Compilation was performed using:

```bash
nvcc -O2 -arch=sm_120 neural_network.cu -o neural_network.exe
```

### 6.3 Program Execution

The compiled executable was run to perform the three kernel unit tests and the complete neural network benchmark.

```bash
neural_network.exe
```

All three standalone kernel tests passed successfully.

## 7. Benchmark Results

The experiment compares three execution configurations over 20 timed passes.

### 7.1 Performance Summary

| Metric | CPU Reference | GPU Kernel Only | GPU End-to-End |
|---|---:|---:|---:|
| Average Latency | 1.154830 ms | 0.027536 ms | 0.114065 ms |
| Speedup | 1.000000× | 41.938918× | 10.124315× |
| Maximum Absolute Error | 0.000000 | 0.000000 | 0.000000 |
| Unit Tests | — | 3/3 Passed | 3/3 Passed |

Additional measurement:

- PCIe transfer overhead: **0.086529 ms**
- PCIe transfer contribution: **75.86%** of total GPU inference latency.

### 7.2 Individual Kernel Tests

The following three operations were tested independently:

1. Matrix Multiplication with Bias
2. ReLU Activation
3. Sigmoid Activation

<badge color="success">3 / 3 unit tests passed</badge>

The complete network output was also compared against the CPU reference, producing a maximum absolute difference of `0.000000`.

### 7.3 Performance Charts

The generated visualizations include:

- Overall CPU and GPU performance dashboard.
- Execution-time comparison using a logarithmic scale.
- GPU speedup analysis.
- PCIe transfer overhead breakdown.

## 8. Performance Analysis

### 8.1 GPU Computation Advantage

The first neural network layer performs:

\[
256\times64\times128=2,097,152
\]

multiply-accumulate operations.

The second layer performs:

\[
256\times10\times64=163,840
\]

operations.

CUDA distributes these calculations across multiple threads, reducing the kernel execution time to **0.027536 ms**, compared with **1.154830 ms** on the CPU.

This results in a **41.94× kernel-only speedup**.

### 8.2 PCIe Memory Transfer Overhead

The complete GPU execution includes transferring input data, weights, and biases from host memory to device memory and copying the final output back.

The transfer overhead is **0.086529 ms**, representing **75.86%** of the total GPU execution time.

Consequently, the end-to-end speedup is **10.12×**, lower than the kernel-only speedup.

Keeping model weights in GPU memory and processing larger batches can help reduce the relative impact of transfer overhead.

### 8.3 CUDA Execution Order

The four kernel operations execute in the default CUDA stream:

`Matrix Multiplication → ReLU → Matrix Multiplication → Sigmoid`

CUDA stream ordering ensures that these operations execute in sequence without requiring explicit host-side synchronization between each layer.

## 9. Viva-Voce Questions

**1. What is a CUDA kernel?**

A CUDA kernel is a function executed in parallel by GPU threads. It is declared using the `__global__` keyword.

**2. Why are boundary checks required?**

CUDA grids may contain extra threads because block dimensions are rounded up. Boundary checks prevent invalid memory access.

**3. Why use `cudaEvent_t` for timing?**

CUDA kernel launches are asynchronous. CUDA events measure GPU execution time accurately on the stream.

**4. Why is end-to-end speedup lower than kernel-only speedup?**

End-to-end execution includes host-to-device and device-to-host memory transfers, which add overhead.

**5. Why is GPU warm-up necessary?**

The first CUDA launch may include context initialization and clock-ramp overhead. A warm-up pass helps obtain more representative timing measurements.

## 10. Conclusion

This experiment successfully implemented three fundamental neural network operations using custom CUDA C++ kernels.

The two-layer feed-forward neural network achieved a **41.94× kernel-only speedup** and a **10.12× end-to-end speedup** compared with the CPU reference.

All three standalone kernel tests passed, and the final GPU output matched the CPU output with a maximum absolute difference of 0.000000.

The results also demonstrated that PCIe data transfers account for 75.86% of end-to-end GPU latency, highlighting the importance of efficient memory management in GPU-based neural network inference.
