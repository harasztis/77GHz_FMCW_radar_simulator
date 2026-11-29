#include "cuda_fft_backend.hpp"

#include <cuda_runtime.h>
#include <cufft.h>

#include <climits>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace radarsim::detail
{
    namespace
    {

        struct CachedBatch {
            cufftHandle plan = 0;
            cufftDoubleComplex *device_data = nullptr;
            std::size_t capacity = 0;
        };

        std::mutex cuda_batch_mutex;
        std::unordered_map<std::uint64_t, CachedBatch> cuda_batch_cache;

        std::uint64_t batch_key(std::size_t transform_size,
                                std::size_t batch_count)
        {
            return static_cast<std::uint64_t>(transform_size) |
                   (static_cast<std::uint64_t>(batch_count) << 32);
        }

        void check_cuda(cudaError_t status, const char *operation)
        {
            if (status != cudaSuccess)
            {
                throw std::runtime_error(std::string(operation) + ": " +
                                         cudaGetErrorString(status));
            }
        }

        void check_cufft(cufftResult status, const char *operation)
        {
            if (status != CUFFT_SUCCESS)
            {
                throw std::runtime_error(std::string(operation) + " failed with cuFFT code " +
                                         std::to_string(static_cast<int>(status)));
            }
        }

    } // namespace

    bool cuda_fft_device_available() noexcept
    {
        int device_count = 0;
        return cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0;
    }

    void cuda_fft_forward_batch(std::vector<std::complex<double>> &data,
                                std::size_t transform_size,
                                std::size_t batch_count)
    {
        if (transform_size == 0 || batch_count == 0 ||
            transform_size > static_cast<std::size_t>(INT_MAX) ||
            batch_count > static_cast<std::size_t>(INT_MAX) ||
            transform_size > data.max_size() / batch_count ||
            data.size() != transform_size * batch_count)
        {
            throw std::invalid_argument("Invalid batched cuFFT dimensions");
        }
        if (!cuda_fft_device_available())
        {
            throw std::runtime_error("GPU FFT requested, but no CUDA device is available");
        }

        static_assert(sizeof(std::complex<double>) ==
                      sizeof(cufftDoubleComplex));
        static_assert(alignof(std::complex<double>) <=
                      alignof(cufftDoubleComplex));

        const std::size_t count = data.size();
        std::lock_guard<std::mutex> lock(cuda_batch_mutex);
        CachedBatch &cached = cuda_batch_cache[batch_key(transform_size,
                                                         batch_count)];
        try
        {
            if (cached.capacity < count)
            {
                if (cached.device_data != nullptr)
                {
                    check_cuda(cudaFree(cached.device_data),
                               "cudaFree old batch buffer");
                }
                check_cuda(cudaMalloc(
                               reinterpret_cast<void **>(&cached.device_data),
                               count * sizeof(cufftDoubleComplex)),
                           "cudaMalloc");
                cached.capacity = count;
            }
            if (cached.plan == 0)
            {
                int length = static_cast<int>(transform_size);
                const int batch = static_cast<int>(batch_count);
                check_cufft(cufftPlanMany(&cached.plan, 1, &length, nullptr,
                                          1, length, nullptr, 1, length,
                                          CUFFT_Z2Z, batch),
                            "cufftPlanMany");
            }

            check_cuda(cudaMemcpy(cached.device_data, data.data(),
                                  count * sizeof(std::complex<double>),
                                  cudaMemcpyHostToDevice),
                       "cudaMemcpy host to device");
            check_cufft(cufftExecZ2Z(cached.plan, cached.device_data,
                                     cached.device_data, CUFFT_FORWARD),
                        "cufftExecZ2Z");
            check_cuda(cudaMemcpy(data.data(), cached.device_data,
                                  count * sizeof(std::complex<double>),
                                  cudaMemcpyDeviceToHost),
                       "cudaMemcpy device to host");
        }
        catch (...)
        {
            throw;
        }
    }

} // namespace radarsim::detail