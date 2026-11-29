#include "radarsim.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "cuda_fft_backend.hpp"
#include "pocketfft_hdronly.h"

namespace radarsim {
namespace {

std::size_t fft_size_or(std::size_t requested, std::size_t fallback) {
  return requested == 0 ? fallback : requested;
}

std::size_t checked_product(std::size_t lhs, std::size_t rhs) {
  if (rhs != 0 && lhs > std::numeric_limits<std::size_t>::max() / rhs) {
    throw std::length_error("DSP dimensions overflow addressable size");
  }
  return lhs * rhs;
}

double window_value(WindowFunction window, std::size_t index,
                    std::size_t length) {
  if (length <= 2 || window == WindowFunction::Rectangular) {
    return 1.0;
  }
  const double phase = 2.0 * std::numbers::pi * static_cast<double>(index) /
                       static_cast<double>(length - 1);
  if (window == WindowFunction::Hann) {
    return 0.5 - 0.5 * std::cos(phase);
  }
  return 0.35875 - 0.48829 * std::cos(phase) + 0.14128 * std::cos(2.0 * phase) -
         0.01168 * std::cos(3.0 * phase);
}

void fft_forward_batch(std::vector<std::complex<double>> &data,
                       std::size_t transform_size, std::size_t batch_count,
                       ComputeBackend backend) {
  if (backend == ComputeBackend::GPU) {
    detail::cuda_fft_forward_batch(data, transform_size, batch_count);
    return;
  }
  std::vector<std::complex<double>> output(data.size());
  const pocketfft::shape_t shape{transform_size};
  const pocketfft::stride_t strides{
      static_cast<std::ptrdiff_t>(sizeof(std::complex<double>))};
  const pocketfft::shape_t axes{0};
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t batch = 0; batch < batch_count; ++batch) {
    const std::size_t offset = batch * transform_size;
    pocketfft::c2c(shape, strides, strides, axes, true, data.data() + offset,
                   output.data() + offset, 1.0);
  }
  data.swap(output);
}

} // namespace

double RangeDopplerResult::power(std::size_t range, std::size_t doppler) const {
  return power_w.at(range * num_doppler + doppler);
}
double RangeDopplerResult::db(std::size_t range, std::size_t doppler) const {
  return power_db.at(range * num_doppler + doppler);
}

bool compute_backend_available(ComputeBackend backend) noexcept {
  switch (backend) {
  case ComputeBackend::CPU:
    return true;
  case ComputeBackend::GPU:
    return detail::cuda_fft_device_available();
  }
  return false;
}

RangeDopplerResult process_range_doppler(const RadarConfig &config,
                                         const RadarCube &cube, DspConfig dsp) {
  const ValidationReport validation = config.validate();
  if (!validation) {
    throw std::invalid_argument(validation.errors.front());
  }
  if (cube.num_rx() != config.num_rx || cube.num_tx() != config.num_tx ||
      cube.num_slow() != config.num_slow ||
      cube.num_fast() != config.num_fast) {
    throw std::invalid_argument(
        "RadarCube dimensions do not match RadarConfig");
  }
  if (!compute_backend_available(dsp.compute_backend)) {
    throw std::runtime_error(
        "GPU FFT requested, but CUDA support or a CUDA device is unavailable");
  }
  const std::size_t fft_fast = fft_size_or(dsp.fft_fast, config.num_fast);
  const std::size_t fft_slow = fft_size_or(dsp.fft_slow, config.num_slow);
  if (fft_fast < config.num_fast || fft_slow < config.num_slow ||
      fft_fast < 2) {
    throw std::invalid_argument(
        "FFT sizes cannot be smaller than cube dimensions");
  }

  const std::size_t channel_count =
      checked_product(config.num_rx, config.num_tx);
  const std::size_t fast_transform_count =
      checked_product(channel_count, config.num_slow);
  const std::size_t fast_data_size =
      checked_product(fast_transform_count, fft_fast);

  RangeDopplerResult result;
  result.num_range = fft_fast / 2;
  result.num_doppler = fft_slow;
  result.range_axis_m.resize(result.num_range);
  result.velocity_axis_m_per_s.resize(fft_slow);
  result.power_w.assign(checked_product(result.num_range, fft_slow), 0.0);
  result.power_db.resize(result.power_w.size());

  const double range_step =
      speed_of_light_m_per_s * config.fs_hz /
      (2.0 * config.slope_hz_per_s() * static_cast<double>(fft_fast));
  const double velocity_step =
      config.wavelength_m() / (2.0 * config.effective_chirp_repetition_s() *
                               static_cast<double>(fft_slow));
  double fast_window_sum = 0.0;
  double slow_window_sum = 0.0;
  for (std::size_t fast = 0; fast < config.num_fast; ++fast) {
    fast_window_sum += window_value(dsp.window, fast, config.num_fast);
  }
  for (std::size_t slow = 0; slow < config.num_slow; ++slow) {
    slow_window_sum += window_value(dsp.window, slow, config.num_slow);
  }
  const double power_scale = 1.0 / (fast_window_sum * fast_window_sum *
                                    slow_window_sum * slow_window_sum);
  for (std::size_t range = 0; range < result.num_range; ++range) {
    result.range_axis_m[range] = static_cast<double>(range) * range_step;
  }
  for (std::size_t doppler = 0; doppler < fft_slow; ++doppler) {
    const auto signed_bin = static_cast<std::ptrdiff_t>(doppler) -
                            static_cast<std::ptrdiff_t>(fft_slow / 2);
    result.velocity_axis_m_per_s[doppler] =
        static_cast<double>(signed_bin) * velocity_step;
  }

  std::vector<std::complex<double>> fast_data(fast_data_size);
  for (std::size_t channel = 0; channel < channel_count; ++channel) {
    const std::size_t rx = channel / config.num_tx;
    const std::size_t tx = channel % config.num_tx;
    for (std::size_t slow = 0; slow < config.num_slow; ++slow) {
      const std::size_t offset = (channel * config.num_slow + slow) * fft_fast;
      for (std::size_t fast = 0; fast < config.num_fast; ++fast) {
        const auto sample = cube(rx, tx, slow, fast);
        fast_data[offset + fast] =
            std::complex<double>(sample.real(), sample.imag()) *
            window_value(dsp.window, fast, config.num_fast);
      }
    }
  }
  fft_forward_batch(fast_data, fft_fast, fast_transform_count,
                    dsp.compute_backend);

  const std::size_t slow_transform_count =
      checked_product(channel_count, result.num_range);
  std::vector<std::complex<double>> slow_data(
      checked_product(slow_transform_count, fft_slow));
  for (std::size_t channel = 0; channel < channel_count; ++channel) {
    for (std::size_t range = 0; range < result.num_range; ++range) {
      const std::size_t slow_offset =
          (channel * result.num_range + range) * fft_slow;
      for (std::size_t slow = 0; slow < config.num_slow; ++slow) {
        const std::size_t fast_offset =
            (channel * config.num_slow + slow) * fft_fast;
        std::complex<double> sample = fast_data[fast_offset + range];
        if (range != 0 && range * 2 != fft_fast) {
          sample += fast_data[fast_offset + fft_fast - range];
        }
        slow_data[slow_offset + slow] =
            sample * window_value(dsp.window, slow, config.num_slow);
      }
    }
  }
  fft_forward_batch(slow_data, fft_slow, slow_transform_count,
                    dsp.compute_backend);

  for (std::size_t channel = 0; channel < channel_count; ++channel) {
    for (std::size_t range = 0; range < result.num_range; ++range) {
      const std::size_t offset =
          (channel * result.num_range + range) * fft_slow;
      for (std::size_t bin = 0; bin < fft_slow; ++bin) {
        const std::size_t shifted = (bin + fft_slow / 2) % fft_slow;
        result.power_w[range * fft_slow + shifted] +=
            std::norm(slow_data[offset + bin]) * power_scale;
      }
    }
  }
  for (std::size_t index = 0; index < result.power_w.size(); ++index) {
    result.power_db[index] =
        10.0 * std::log10(std::max(result.power_w[index], 1.0e-30));
  }
  return result;
}

} // namespace radarsim