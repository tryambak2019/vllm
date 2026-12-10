// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                               \
  do {                                                                 \
    const cudaError_t error = (call);                                  \
    if (error != cudaSuccess) {                                        \
      std::cerr << #call << ": " << cudaGetErrorString(error) << '\n'; \
      std::exit(2);                                                    \
    }                                                                  \
  } while (false)

__global__ void copy_kernel(const float* input, float* output, int size) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < size) output[index] = input[index];
}

__global__ void scale_kernel(float* output, int size) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < size) output[index] *= 0.5F;
}

struct Template {
  int rows;
  int size;
  float* input = nullptr;
  float* output = nullptr;
  cudaGraph_t graph = nullptr;
};

Template capture(int rows, cudaStream_t stream) {
  Template item{rows, rows * 256};
  std::vector<float> input(item.size);
  for (int index = 0; index < item.size; ++index) input[index] = index;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&item.input),
                        item.size * sizeof(float)));
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&item.output),
                        item.size * sizeof(float)));
  CUDA_CHECK(cudaMemcpyAsync(item.input, input.data(),
                             item.size * sizeof(float), cudaMemcpyHostToDevice,
                             stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  const int blocks = (item.size + 255) / 256;
  copy_kernel<<<blocks, 256, 0, stream>>>(item.input, item.output, item.size);
  scale_kernel<<<blocks, 256, 0, stream>>>(item.output, item.size);
  CUDA_CHECK(cudaStreamEndCapture(stream, &item.graph));
  return item;
}

void update(cudaGraphExec_t executable, cudaGraph_t graph) {
  cudaGraphExecUpdateResultInfo info{};
  CUDA_CHECK(cudaGraphExecUpdate(executable, graph, &info));
  if (info.result != cudaGraphExecUpdateSuccess) {
    std::cerr << "cudaGraphExecUpdate result=" << info.result << '\n';
    std::exit(3);
  }
}

int main(int argc, char** argv) {
  constexpr int launches = 200;
  constexpr int max_size = 31 * 256;
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  std::vector<Template> templates;
  for (const int rows : {1, 7, 31}) templates.push_back(capture(rows, stream));

  cudaGraphExec_t executable;
  constexpr unsigned long long flags =
      cudaGraphInstantiateFlagAutoFreeOnLaunch |
      cudaGraphInstantiateFlagUseNodePriority;
  CUDA_CHECK(
      cudaGraphInstantiateWithFlags(&executable, templates[0].graph, flags));

  if (argc != 2) {
    std::cerr << "usage: cudagraph_exec_update_raw ORDER_CSV\n";
    return 2;
  }
  std::vector<int> order;
  std::stringstream order_stream(argv[1]);
  std::string value;
  while (std::getline(order_stream, value, ','))
    order.push_back(std::stoi(value));
  if (order.size() != launches ||
      std::any_of(order.begin(), order.end(),
                  [](int index) { return index < 0 || index > 2; })) {
    std::cerr << "ORDER_CSV must contain 200 values in [0, 2]\n";
    return 2;
  }

  float* snapshots;
  CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&snapshots),
                        launches * max_size * sizeof(float)));
  for (int launch = 0; launch < launches; ++launch) {
    const int target = order[launch];
    if (target != 0) update(executable, templates[target].graph);
    CUDA_CHECK(cudaGraphLaunch(executable, stream));
    if (target != 0) update(executable, templates[0].graph);
    CUDA_CHECK(cudaMemcpyAsync(snapshots + launch * max_size,
                               templates[target].output,
                               templates[target].size * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<float> actual(launches * max_size);
  CUDA_CHECK(cudaMemcpy(actual.data(), snapshots, actual.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  long long mismatches = 0;
  int first_launch = -1;
  int first_template = -1;
  int first_index = -1;
  for (int launch = 0; launch < launches; ++launch) {
    const int target = order[launch];
    for (int index = 0; index < templates[target].size; ++index) {
      if (actual[launch * max_size + index] != index * 0.5F) {
        ++mismatches;
        if (first_launch < 0) {
          first_launch = launch;
          first_template = target;
          first_index = index;
        }
      }
    }
  }

  int driver_version;
  int runtime_version;
  CUDA_CHECK(cudaDriverGetVersion(&driver_version));
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
  std::cout << "{\"correct\":" << (mismatches == 0 ? "true" : "false")
            << ",\"driver_version\":" << driver_version
            << ",\"first_index\":" << first_index
            << ",\"first_launch\":" << first_launch
            << ",\"first_template\":" << first_template
            << ",\"launches\":" << launches << ",\"mismatches\":" << mismatches
            << ",\"runtime_version\":" << runtime_version << "}\n";

  CUDA_CHECK(cudaFree(snapshots));
  CUDA_CHECK(cudaGraphExecDestroy(executable));
  for (auto& item : templates) {
    CUDA_CHECK(cudaGraphDestroy(item.graph));
    CUDA_CHECK(cudaFree(item.output));
    CUDA_CHECK(cudaFree(item.input));
  }
  CUDA_CHECK(cudaStreamDestroy(stream));
  return mismatches == 0 ? 0 : 1;
}
