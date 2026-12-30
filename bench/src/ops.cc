#include "gork/ops.hh"
#include "gork/Tensor.hh"
#include <benchmark/benchmark.h>
#include <benchmark/registration.h>
#include <benchmark/utils.h>

static void BM_Add(benchmark::State &state) {
    gork::Tensor<float> tensor0{4096, 4096};
    gork::Tensor<float> tensor1{4096, 4096};

    tensor0.fill(6.0);
    tensor1.fill(7.0);

    for (auto _ : state) {
        auto result = gork::ops::add(tensor0, tensor1);
        benchmark::DoNotOptimize(result);
    }
}

BENCHMARK(BM_Add);

static void BM_MatMul(benchmark::State &state) {
    gork::Tensor<float> tensor0{100, 100};
    gork::Tensor<float> tensor1{100, 100};

    tensor0.fill(6.0);
    tensor1.fill(7.0);

    for (auto _ : state) {
        auto result = gork::ops::matmul(tensor0, tensor1);
        benchmark::DoNotOptimize(result);
    }
}

BENCHMARK(BM_MatMul);

static void BM_MatMulRaw(benchmark::State &state) {
    gork::Tensor<float> tensor0{100, 100};
    gork::Tensor<float> tensor1{100, 100};
    gork::Tensor<float> result{100, 100};

    tensor0.fill(6.0);
    tensor1.fill(7.0);

    for (auto _ : state) {
        gork::ops::matmulRaw(result.data_, tensor0.data_, tensor1.data_, tensor0.shape_[0],
                             tensor0.shape_[1], tensor1.shape_[0], tensor1.shape_[1]);
        benchmark::DoNotOptimize(result);
    }
}

BENCHMARK(BM_MatMulRaw);
