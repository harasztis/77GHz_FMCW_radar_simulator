#include "radarsim.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include "pocketfft_hdronly.h"

namespace radarsim {
namespace {

std::size_t fft_size_or(std::size_t requested, std::size_t fallback) {
  return requested == 0 ? fallback : requested;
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

std::vector<std::complex<double>>
fft_forward(const std::vector<std::complex<double>> &input,
            std::size_t output_size) {
  std::vector<std::complex<double>> padded(output_size);
  std::copy_n(input.begin(), std::min(input.size(), output_size),
              padded.begin());
  std::vector<std::complex<double>> output(output_size);
  const pocketfft::shape_t shape{output_size};
  const pocketfft::stride_t strides{
      static_cast<std::ptrdiff_t>(sizeof(std::complex<double>))};
  const pocketfft::shape_t axes{0};
  pocketfft::c2c(shape, strides, strides, axes, true, padded.data(),
                 output.data(), 1.0);
  return output;
}

} // namespace

double RangeDopplerResult::power(std::size_t range, std::size_t doppler) const {
  return power_w.at(range * num_doppler + doppler);
}
double RangeDopplerResult::db(std::size_t range, std::size_t doppler) const {
  return power_db.at(range * num_doppler + doppler);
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
  const std::size_t fft_fast = fft_size_or(dsp.fft_fast, config.num_fast);
  const std::size_t fft_slow = fft_size_or(dsp.fft_slow, config.num_slow);
  if (fft_fast < config.num_fast || fft_slow < config.num_slow ||
      fft_fast < 2) {
    throw std::invalid_argument(
        "FFT sizes cannot be smaller than cube dimensions");
  }

  RangeDopplerResult result;
  result.num_range = fft_fast / 2;
  result.num_doppler = fft_slow;
  result.range_axis_m.resize(result.num_range);
  result.velocity_axis_m_per_s.resize(fft_slow);
  result.power_w.assign(result.num_range * fft_slow, 0.0);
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

  for (std::size_t rx = 0; rx < config.num_rx; ++rx) {
    for (std::size_t tx = 0; tx < config.num_tx; ++tx) {
      std::vector<std::vector<std::complex<double>>> range_spectra(
          config.num_slow, std::vector<std::complex<double>>(result.num_range));
      for (std::size_t slow = 0; slow < config.num_slow; ++slow) {
        std::vector<std::complex<double>> fast_input(fft_fast);
        for (std::size_t fast = 0; fast < config.num_fast; ++fast) {
          const auto sample = cube(rx, tx, slow, fast);
          fast_input[fast] =
              std::complex<double>(sample.real(), sample.imag()) *
              window_value(dsp.window, fast, config.num_fast);
        }
        const auto spectrum = fft_forward(fast_input, fft_fast);
        for (std::size_t range = 0; range < result.num_range; ++range) {
          range_spectra[slow][range] = spectrum[range];
          if (range != 0 && range * 2 != fft_fast) {
            range_spectra[slow][range] += spectrum[fft_fast - range];
          }
        }
      }

      for (std::size_t range = 0; range < result.num_range; ++range) {
        std::vector<std::complex<double>> slow_input(fft_slow);
        for (std::size_t slow = 0; slow < config.num_slow; ++slow) {
          slow_input[slow] = range_spectra[slow][range] *
                             window_value(dsp.window, slow, config.num_slow);
        }
        const auto spectrum = fft_forward(slow_input, fft_slow);
        for (std::size_t bin = 0; bin < fft_slow; ++bin) {
          const std::size_t shifted = (bin + fft_slow / 2) % fft_slow;
          result.power_w[range * fft_slow + shifted] +=
              std::norm(spectrum[bin]) * power_scale;
        }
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