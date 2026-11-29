#pragma once

#include <complex>
#include <cstddef>
#include <vector>

namespace radarsim::detail {

bool cuda_fft_device_available() noexcept;
void cuda_fft_forward_batch(std::vector<std::complex<double>> &data,
                            std::size_t transform_size,
                            std::size_t batch_count);

} // namespace radarsim::detail