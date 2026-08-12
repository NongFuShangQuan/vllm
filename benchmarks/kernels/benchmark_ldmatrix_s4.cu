// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// CUDA 13.4 Developer Preview performance data must not be published,
// reported, or compared. Use check mode with the preview.

#include <cuda_runtime.h>

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if CUDART_VERSION < 13040
  #error "ldmatrix.s8.s4 requires CUDA 13.4 or newer"
#endif

namespace {

constexpr int kWarpSize = 32;
constexpr int kMatrixRows = 8;
constexpr int kMatrixColumns = 16;
constexpr int kPackedRowBytes = kMatrixColumns / 2;
constexpr int kNumMatrices = 4;
constexpr int kRegistersPerLane = 4;
constexpr int kLegacyWordsPerLane = 2;
constexpr int kLayoutBytes = kNumMatrices * kMatrixRows * kPackedRowBytes;

static_assert(kLayoutBytes ==
              kWarpSize * kLegacyWordsPerLane * sizeof(std::uint32_t));

#define CUDA_CHECK(call)                             \
  do {                                               \
    cudaError_t error = call;                        \
    if (error != cudaSuccess) {                      \
      std::fprintf(stderr, "%s failed: %s\n", #call, \
                   cudaGetErrorString(error));       \
      std::exit(EXIT_FAILURE);                       \
    }                                                \
  } while (0)

struct Options {
  bool benchmark = false;
  int iterations = 10000;
  int blocks = 0;
  int warps_per_block = 4;
  int repeats = 20;
  int warmup = 3;
};

__host__ __device__ int8_t logical_value(int matrix, int row, int column) {
  return static_cast<int8_t>(((matrix * 7 + row * 3 + column * 5) & 0xF) - 8);
}

std::vector<std::uint8_t> make_ldmatrix_layout() {
  std::vector<std::uint8_t> packed(kLayoutBytes);
  for (int matrix = 0; matrix < kNumMatrices; ++matrix) {
    for (int row = 0; row < kMatrixRows; ++row) {
      for (int column = 0; column < kMatrixColumns; column += 2) {
        std::uint8_t low =
            static_cast<std::uint8_t>(logical_value(matrix, row, column)) & 0xF;
        std::uint8_t high =
            static_cast<std::uint8_t>(logical_value(matrix, row, column + 1)) &
            0xF;
        int index = (matrix * kMatrixRows + row) * kPackedRowBytes + column / 2;
        packed[index] = low | (high << 4);
      }
    }
  }
  return packed;
}

std::vector<std::uint32_t> make_legacy_layout() {
  std::vector<std::uint32_t> packed(kWarpSize * kLegacyWordsPerLane);
  for (int lane = 0; lane < kWarpSize; ++lane) {
    int row = lane / 4;
    int first_column = (lane % 4) * 4;
    for (int pair = 0; pair < kLegacyWordsPerLane; ++pair) {
      std::uint32_t word = 0;
      for (int byte = 0; byte < 4; ++byte) {
        int low_matrix = pair * 2;
        int high_matrix = low_matrix + 1;
        std::uint8_t low = static_cast<std::uint8_t>(
            logical_value(low_matrix, row, first_column + byte) + 8);
        std::uint8_t high = static_cast<std::uint8_t>(
            logical_value(high_matrix, row, first_column + byte) + 8);
        word |= static_cast<std::uint32_t>(low | (high << 4)) << (byte * 8);
      }
      packed[lane * kLegacyWordsPerLane + pair] = word;
    }
  }
  return packed;
}

std::vector<std::uint32_t> make_expected_output() {
  std::vector<std::uint32_t> output(kWarpSize * kRegistersPerLane);
  for (int lane = 0; lane < kWarpSize; ++lane) {
    int row = lane / 4;
    int first_column = (lane % 4) * 4;
    for (int matrix = 0; matrix < kNumMatrices; ++matrix) {
      std::uint32_t word = 0;
      for (int byte = 0; byte < 4; ++byte) {
        std::uint8_t value = static_cast<std::uint8_t>(
            logical_value(matrix, row, first_column + byte));
        word |= static_cast<std::uint32_t>(value) << (byte * 8);
      }
      output[lane * kRegistersPerLane + matrix] = word;
    }
  }
  return output;
}

__device__ __forceinline__ std::uint32_t shared_address(const void* pointer) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ void load_ldmatrix_s4(
    std::uint32_t (&registers)[kRegistersPerLane], const void* pointer) {
  std::uint32_t address = shared_address(pointer);
  asm volatile(
      "ldmatrix.sync.aligned.m8n16.x4.shared::cta.s8.s4 "
      "{%0,%1,%2,%3}, [%4];\n"
      : "=r"(registers[0]), "=r"(registers[1]), "=r"(registers[2]),
        "=r"(registers[3])
      : "r"(address));
}

__device__ __forceinline__ void load_shared_u32x2(const void* pointer,
                                                  std::uint32_t& first,
                                                  std::uint32_t& second) {
  std::uint32_t address = shared_address(pointer);
  asm volatile("ld.volatile.shared.v2.u32 {%0,%1}, [%2];\n"
               : "=r"(first), "=r"(second)
               : "r"(address));
}

__device__ __forceinline__ void unpack_legacy(std::uint32_t value,
                                              std::uint32_t (&registers)[2]) {
  constexpr std::uint32_t repeated_zp = 0x08080808;
  constexpr std::uint32_t mask = 0x80808080;

  registers[0] = (((value & 0x0F0F0F0F) | mask) - repeated_zp) ^ mask;
  value >>= 4;
  registers[1] = (((value & 0x0F0F0F0F) | mask) - repeated_zp) ^ mask;
}

template <bool UseLdmatrix>
__global__ void transform_kernel(const std::uint8_t* input,
                                 std::uint32_t* output, int iterations) {
  extern __shared__ uint4 shared_words[];
  auto* shared = reinterpret_cast<std::uint8_t*>(shared_words);

  int lane = threadIdx.x % kWarpSize;
  int warp = threadIdx.x / kWarpSize;
  auto* warp_shared = shared + warp * kLayoutBytes;
  for (int index = lane; index < kLayoutBytes; index += kWarpSize) {
    warp_shared[index] = input[index];
  }
  __syncthreads();

  std::uint32_t accumulators[kRegistersPerLane]{};
#pragma unroll 1
  for (int iteration = 0; iteration < iterations; ++iteration) {
    std::uint32_t registers[kRegistersPerLane];
    if constexpr (UseLdmatrix) {
      load_ldmatrix_s4(registers, warp_shared + lane * kPackedRowBytes);
    } else {
      const void* first = warp_shared + lane * kLegacyWordsPerLane * 4;
      std::uint32_t q0;
      std::uint32_t q1;
      load_shared_u32x2(first, q0, q1);
      std::uint32_t first_pair[2];
      std::uint32_t second_pair[2];
      unpack_legacy(q0, first_pair);
      unpack_legacy(q1, second_pair);
      registers[0] = first_pair[0];
      registers[1] = first_pair[1];
      registers[2] = second_pair[0];
      registers[3] = second_pair[1];
    }
#pragma unroll
    for (int index = 0; index < kRegistersPerLane; ++index) {
      accumulators[index] ^= registers[index];
    }
  }

  int warps_per_block = blockDim.x / kWarpSize;
  int global_warp = blockIdx.x * warps_per_block + warp;
  int output_offset = (global_warp * kWarpSize + lane) * kRegistersPerLane;
#pragma unroll
  for (int index = 0; index < kRegistersPerLane; ++index) {
    output[output_offset + index] = accumulators[index];
  }
}

bool validate_output(const char* path, const std::vector<std::uint32_t>& actual,
                     const std::vector<std::uint32_t>& expected) {
  for (int lane = 0; lane < kWarpSize; ++lane) {
    for (int reg = 0; reg < kRegistersPerLane; ++reg) {
      int index = lane * kRegistersPerLane + reg;
      if (actual[index] == expected[index]) {
        continue;
      }
      for (int byte = 0; byte < 4; ++byte) {
        std::int8_t actual_byte =
            static_cast<std::int8_t>(actual[index] >> (byte * 8));
        std::int8_t expected_byte =
            static_cast<std::int8_t>(expected[index] >> (byte * 8));
        if (actual_byte != expected_byte) {
          std::fprintf(stderr,
                       "%s mismatch: lane=%d register=%d byte=%d "
                       "expected=%d actual=%d\n",
                       path, lane, reg, byte, expected_byte, actual_byte);
          return false;
        }
      }
    }
  }
  return true;
}

template <bool UseLdmatrix>
float time_path(const std::uint8_t* input, std::uint32_t* output,
                const Options& options) {
  int threads = options.warps_per_block * kWarpSize;
  std::size_t shared_bytes = options.warps_per_block * kLayoutBytes;

  for (int index = 0; index < options.warmup; ++index) {
    transform_kernel<UseLdmatrix><<<options.blocks, threads, shared_bytes>>>(
        input, output, options.iterations);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start;
  cudaEvent_t stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start));
  for (int index = 0; index < options.repeats; ++index) {
    transform_kernel<UseLdmatrix><<<options.blocks, threads, shared_bytes>>>(
        input, output, options.iterations);
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  CUDA_CHECK(cudaGetLastError());

  float milliseconds;
  CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaEventDestroy(start));
  return milliseconds;
}

int parse_positive(const char* option, const char* value) {
  char* end = nullptr;
  long parsed = std::strtol(value, &end, 10);
  if (*value == '\0' || *end != '\0' || parsed <= 0 || parsed > INT_MAX) {
    std::fprintf(stderr, "invalid value for %s: %s\n", option, value);
    std::exit(EXIT_FAILURE);
  }
  return static_cast<int>(parsed);
}

void print_usage(const char* program) {
  std::printf(
      "Usage: %s [--mode check|benchmark] [--iterations N] [--blocks N] "
      "[--warps-per-block N] [--repeats N] [--warmup N]\n",
      program);
}

Options parse_options(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    if (std::strcmp(argv[index], "--help") == 0) {
      print_usage(argv[0]);
      std::exit(EXIT_SUCCESS);
    }
    if (index + 1 >= argc) {
      std::fprintf(stderr, "missing value for %s\n", argv[index]);
      std::exit(EXIT_FAILURE);
    }
    const char* option = argv[index];
    const char* value = argv[++index];
    if (std::strcmp(option, "--mode") == 0) {
      if (std::strcmp(value, "check") == 0) {
        options.benchmark = false;
      } else if (std::strcmp(value, "benchmark") == 0) {
        options.benchmark = true;
      } else {
        std::fprintf(stderr, "invalid mode: %s\n", value);
        std::exit(EXIT_FAILURE);
      }
    } else if (std::strcmp(option, "--iterations") == 0) {
      options.iterations = parse_positive(option, value);
    } else if (std::strcmp(option, "--blocks") == 0) {
      options.blocks = parse_positive(option, value);
    } else if (std::strcmp(option, "--warps-per-block") == 0) {
      options.warps_per_block = parse_positive(option, value);
    } else if (std::strcmp(option, "--repeats") == 0) {
      options.repeats = parse_positive(option, value);
    } else if (std::strcmp(option, "--warmup") == 0) {
      options.warmup = parse_positive(option, value);
    } else {
      std::fprintf(stderr, "unknown option: %s\n", option);
      std::exit(EXIT_FAILURE);
    }
  }
  return options;
}

bool supported_device(const cudaDeviceProp& properties) {
  return (properties.major == 9 && properties.minor == 0) ||
         (properties.major == 10 &&
          (properties.minor == 0 || properties.minor == 3 ||
           properties.minor == 7)) ||
         (properties.major == 11 && properties.minor == 0) ||
         (properties.major == 12 &&
          (properties.minor == 0 || properties.minor == 1));
}

}  // namespace

int main(int argc, char** argv) {
  Options options = parse_options(argc, argv);

  cudaDeviceProp properties;
  CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
  if (!supported_device(properties)) {
    std::fprintf(stderr, "unsupported compute capability %d.%d\n",
                 properties.major, properties.minor);
    return EXIT_FAILURE;
  }
  if (options.blocks == 0) {
    options.blocks = properties.multiProcessorCount * 4;
  }
  if (options.blocks > properties.maxGridSize[0]) {
    std::fprintf(stderr, "block count exceeds the device limit\n");
    return EXIT_FAILURE;
  }
  if (options.warps_per_block > properties.maxThreadsPerBlock / kWarpSize) {
    std::fprintf(stderr, "warps per block exceed the device limit\n");
    return EXIT_FAILURE;
  }
  std::size_t shared_bytes =
      static_cast<std::size_t>(options.warps_per_block) * kLayoutBytes;
  if (shared_bytes > properties.sharedMemPerBlock) {
    std::fprintf(stderr, "shared memory size exceeds the device limit\n");
    return EXIT_FAILURE;
  }

  std::vector<std::uint8_t> ldmatrix_input = make_ldmatrix_layout();
  std::vector<std::uint32_t> legacy_input_words = make_legacy_layout();
  std::vector<std::uint32_t> expected = make_expected_output();
  std::vector<std::uint32_t> ldmatrix_output(expected.size());
  std::vector<std::uint32_t> legacy_output(expected.size());

  std::uint8_t* device_ldmatrix_input;
  std::uint8_t* device_legacy_input;
  std::uint32_t* device_ldmatrix_output;
  std::uint32_t* device_legacy_output;
  CUDA_CHECK(cudaMalloc(&device_ldmatrix_input, kLayoutBytes));
  CUDA_CHECK(cudaMalloc(&device_legacy_input, kLayoutBytes));
  CUDA_CHECK(cudaMalloc(&device_ldmatrix_output,
                        expected.size() * sizeof(std::uint32_t)));
  CUDA_CHECK(cudaMalloc(&device_legacy_output,
                        expected.size() * sizeof(std::uint32_t)));
  CUDA_CHECK(cudaMemcpy(device_ldmatrix_input, ldmatrix_input.data(),
                        kLayoutBytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device_legacy_input, legacy_input_words.data(),
                        kLayoutBytes, cudaMemcpyHostToDevice));

  transform_kernel<true><<<1, kWarpSize, kLayoutBytes>>>(
      device_ldmatrix_input, device_ldmatrix_output, 1);
  transform_kernel<false><<<1, kWarpSize, kLayoutBytes>>>(
      device_legacy_input, device_legacy_output, 1);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(ldmatrix_output.data(), device_ldmatrix_output,
                        expected.size() * sizeof(std::uint32_t),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(legacy_output.data(), device_legacy_output,
                        expected.size() * sizeof(std::uint32_t),
                        cudaMemcpyDeviceToHost));

  bool valid = validate_output("ldmatrix.s8.s4", ldmatrix_output, expected) &&
               validate_output("legacy LDS+unpack", legacy_output, expected);
  if (!valid) {
    return EXIT_FAILURE;
  }
  std::printf(
      "CHECK passed: 512 S4 values, 256 shared-memory input bytes, "
      "four registers per lane\n");

  if (options.benchmark) {
    std::fprintf(
        stderr,
        "WARNING: only report performance when the CUDA toolchain license "
        "permits it.\n");
    std::size_t output_words = static_cast<std::size_t>(options.blocks) *
                               options.warps_per_block * kWarpSize *
                               kRegistersPerLane;
    CUDA_CHECK(cudaFree(device_ldmatrix_output));
    CUDA_CHECK(cudaFree(device_legacy_output));
    CUDA_CHECK(cudaMalloc(&device_ldmatrix_output,
                          output_words * sizeof(std::uint32_t)));
    CUDA_CHECK(cudaMalloc(&device_legacy_output,
                          output_words * sizeof(std::uint32_t)));

    float ldmatrix_ms =
        time_path<true>(device_ldmatrix_input, device_ldmatrix_output, options);
    float legacy_ms =
        time_path<false>(device_legacy_input, device_legacy_output, options);
    double warp_transforms = static_cast<double>(options.blocks) *
                             options.warps_per_block * options.iterations *
                             options.repeats;
    double ldmatrix_gtransforms_per_second =
        warp_transforms / ldmatrix_ms / 1e6;
    double legacy_gtransforms_per_second = warp_transforms / legacy_ms / 1e6;
    std::printf("BENCH blocks=%d warps_per_block=%d iterations=%d repeats=%d\n",
                options.blocks, options.warps_per_block, options.iterations,
                options.repeats);
    std::printf("elapsed_ms ldmatrix=%.6f legacy=%.6f\n", ldmatrix_ms,
                legacy_ms);
    std::printf(
        "Aggregate steady-state throughput "
        "(includes four XOR sinks per lane per transform):\n");
    std::printf("ldmatrix.s8.s4: %.6f Gwarp-transforms/s\n",
                ldmatrix_gtransforms_per_second);
    std::printf("legacy LDS+unpack: %.6f Gwarp-transforms/s\n",
                legacy_gtransforms_per_second);
    std::printf(
        "ldmatrix/legacy throughput ratio: %.6f\n",
        ldmatrix_gtransforms_per_second / legacy_gtransforms_per_second);
  }

  CUDA_CHECK(cudaFree(device_legacy_output));
  CUDA_CHECK(cudaFree(device_ldmatrix_output));
  CUDA_CHECK(cudaFree(device_legacy_input));
  CUDA_CHECK(cudaFree(device_ldmatrix_input));
  return EXIT_SUCCESS;
}
