#include "cuda_fft_backend.hpp"

#ifndef RADARSIM_HAS_CUDA

#include <stdexcept>

namespace radarsim::detail {

bool cuda_fft_device_available() noexcept { return false; }

void cuda_fft_forward_batch(std::vector<std::complex<double>> &, std::size_t,
                            std::size_t) {
  throw std::runtime_error(
      "GPU FFT requested, but radarsim was built without CUDA support");
}

} // namespace radarsim::detail

#endif