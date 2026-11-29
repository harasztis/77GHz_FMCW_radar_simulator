#include "cuda_fft_backend.hpp"

#include <cuda_runtime.h>
#include <cufft.h>

#include <climits>
#include <stdexcept>
#include <string>
#include <vector>

namespace radarsim::detail
{
    namespace
    {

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

        const std::size_t count = data.size();
        std::vector<cufftDoubleComplex> host_data(count);
        for (std::size_t index = 0; index < count; ++index)
        {
            host_data[index].x = data[index].real();
            host_data[index].y = data[index].imag();
        }

        cufftDoubleComplex *device_data = nullptr;
        cufftHandle plan = 0;
        try
        {
            check_cuda(cudaMalloc(reinterpret_cast<void **>(&device_data),
                                  count * sizeof(cufftDoubleComplex)),
                       "cudaMalloc");
            check_cuda(cudaMemcpy(device_data, host_data.data(),
                                  count * sizeof(cufftDoubleComplex),
                                  cudaMemcpyHostToDevice),
                       "cudaMemcpy host to device");

            int length = static_cast<int>(transform_size);
            const int batch = static_cast<int>(batch_count);
            check_cufft(cufftPlanMany(&plan, 1, &length, nullptr, 1,
                                      length, nullptr, 1, length, CUFFT_Z2Z, batch),
                        "cufftPlanMany");
            check_cufft(cufftExecZ2Z(plan, device_data, device_data, CUFFT_FORWARD),
                        "cufftExecZ2Z");
            check_cuda(cudaMemcpy(host_data.data(), device_data,
                                  count * sizeof(cufftDoubleComplex),
                                  cudaMemcpyDeviceToHost),
                       "cudaMemcpy device to host");
        }
        catch (...)
        {
            if (plan != 0)
            {
                cufftDestroy(plan);
            }
            if (device_data != nullptr)
            {
                cudaFree(device_data);
            }
            throw;
        }
        check_cufft(cufftDestroy(plan), "cufftDestroy");
        check_cuda(cudaFree(device_data), "cudaFree");

        for (std::size_t index = 0; index < count; ++index)
        {
            data[index] = {host_data[index].x, host_data[index].y};
        }
    }

} // namespace radarsim::detail