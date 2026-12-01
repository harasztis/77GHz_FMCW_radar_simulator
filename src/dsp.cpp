#include "dsp.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>

#include "cuda_fft_backend.hpp"
#include "pocketfft_hdronly.h"

namespace radarsim {
namespace {

constexpr double kMinPowerW = 1.0e-30;
constexpr double kMinRangeM = 0.01;
constexpr double kMinCosine = 1.0e-3;

std::size_t fft_size_or(std::size_t requested, std::size_t fallback) {
  return requested == 0 ? fallback : requested;
}

std::size_t checked_product(std::size_t lhs, std::size_t rhs) {
  if (rhs != 0 && lhs > std::numeric_limits<std::size_t>::max() / rhs) {
    throw std::length_error("DSP dimensions overflow addressable size");
  }
  return lhs * rhs;
}

std::ptrdiff_t to_signed(std::size_t value) {
  return static_cast<std::ptrdiff_t>(value);
}

double power_to_db(double power_w) {
  return 10.0 * std::log10(std::max(power_w, kMinPowerW));
}

template <typename T> void release(std::vector<T> &vector) {
  std::vector<T>().swap(vector);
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

std::vector<double> make_window(WindowFunction window, std::size_t length) {
  std::vector<double> samples(length);
  for (std::size_t index = 0; index < length; ++index) {
    samples[index] = window_value(window, index, length);
  }
  return samples;
}

std::vector<std::complex<double>>
fft_forward_batch_gpu(const std::vector<std::complex<double>> &input,
                      std::size_t transform_size, std::size_t batch_count) {
  std::vector<std::complex<double>> data = input;
  detail::cuda_fft_forward_batch(data, transform_size, batch_count);
  return data;
}

std::vector<std::complex<double>>
fft_forward_batch_cpu(const std::vector<std::complex<double>> &input,
                      std::size_t transform_size, std::size_t batch_count) {
  std::vector<std::complex<double>> output(input.size());
  const pocketfft::shape_t shape{transform_size};
  const pocketfft::stride_t strides{
      static_cast<std::ptrdiff_t>(sizeof(std::complex<double>))};
  const pocketfft::shape_t axes{0};
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (std::ptrdiff_t batch = 0; batch < to_signed(batch_count); ++batch) {
    const std::size_t offset = static_cast<std::size_t>(batch) * transform_size;
    pocketfft::c2c(shape, strides, strides, axes, true, input.data() + offset,
                   output.data() + offset, 1.0);
  }
  return output;
}

std::vector<std::complex<double>>
fft_forward_batch(const std::vector<std::complex<double>> &input,
                  std::size_t transform_size, std::size_t batch_count,
                  ComputeBackend backend) {
  if (backend == ComputeBackend::GPU) {
    return fft_forward_batch_gpu(input, transform_size, batch_count);
  }
  return fft_forward_batch_cpu(input, transform_size, batch_count);
}

std::vector<std::complex<double>>
fft_forward_2d(const std::vector<std::complex<double>> &input, std::size_t rows,
               std::size_t columns) {
  constexpr auto element_size =
      static_cast<std::ptrdiff_t>(sizeof(std::complex<double>));
  std::vector<std::complex<double>> output(input.size());
  const pocketfft::shape_t shape{rows, columns};
  const pocketfft::stride_t strides{
      element_size * static_cast<std::ptrdiff_t>(columns), element_size};
  const pocketfft::shape_t axes{0, 1};
  pocketfft::c2c(shape, strides, strides, axes, true, input.data(),
                 output.data(), 1.0);
  return output;
}

std::size_t strongest_bin(const std::vector<std::complex<double>> &spectrum) {
  const auto strongest = std::max_element(
      spectrum.begin(), spectrum.end(), [](const auto &lhs, const auto &rhs) {
        return std::norm(lhs) < std::norm(rhs);
      });
  return static_cast<std::size_t>(strongest - spectrum.begin());
}

double signed_bin(std::size_t bin, std::size_t size) {
  const bool is_negative_frequency = bin > size / 2;
  return static_cast<double>(is_negative_frequency
                                 ? to_signed(bin) - to_signed(size)
                                 : to_signed(bin));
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

RadarSignalProcessor::RadarSignalProcessor(const RadarConfig &config,
                                           const RadarCube &cube, DspConfig dsp,
                                           const BackendConfig &backend)
    : config_(config), cube_(cube), dsp_(dsp), backend_(backend) {
  validate_inputs();
  resolve_dimensions();
  build_windows();
  build_axes();
}

void RadarSignalProcessor::run() {
  run_frontend();
  run_backend();
}

void RadarSignalProcessor::run_frontend() { radar_frontend(); }

void RadarSignalProcessor::run_backend() { radar_backend(); }

void RadarSignalProcessor::radar_frontend() {
  load_time_signal();
  do_range_fft();
  do_doppler_fft();
  create_nci_spectrum();
}

void RadarSignalProcessor::radar_backend() {
  gos_cfar();
  local_max_detection();
  dv_converter();
  angle_estimation();
  rcs_estimation();
  point_cloud_creation();
}

void RadarSignalProcessor::validate_inputs() const {
  const ValidationReport validation = config_.validate();
  if (!validation) {
    throw std::invalid_argument(validation.errors.front());
  }
  if (!std::isfinite(backend_.cfar.doppler_sidelobe_rejection_db) ||
      backend_.cfar.doppler_sidelobe_rejection_db < 0.0) {
    throw std::invalid_argument(
        "Doppler sidelobe rejection must be finite and non-negative");
  }
  if (cube_.num_rx() != config_.num_rx || cube_.num_tx() != config_.num_tx ||
      cube_.num_slow() != config_.num_slow ||
      cube_.num_fast() != config_.num_fast) {
    throw std::invalid_argument(
        "RadarCube dimensions do not match RadarConfig");
  }
  if (!compute_backend_available(dsp_.compute_backend)) {
    throw std::runtime_error(
        "GPU FFT requested, but CUDA support or a CUDA device is unavailable");
  }
}

void RadarSignalProcessor::resolve_dimensions() {
  fft_fast_ = fft_size_or(dsp_.fft_fast, config_.num_fast);
  fft_slow_ = fft_size_or(dsp_.fft_slow, config_.num_slow);
  if (fft_fast_ < config_.num_fast || fft_slow_ < config_.num_slow ||
      fft_fast_ < 2) {
    throw std::invalid_argument(
        "FFT sizes cannot be smaller than cube dimensions");
  }
  num_range_ = fft_fast_ / 2;
  channel_count_ = checked_product(config_.num_rx, config_.num_tx);
  resolve_array_geometry();
  fast_transform_count_ = checked_product(channel_count_, config_.num_slow);
  slow_transform_count_ = checked_product(channel_count_, num_range_);
}

void RadarSignalProcessor::resolve_array_geometry() {
  const AngleConfig &angle = backend_.angle;
  if (angle.elevation_rows == 0 || channel_count_ % angle.elevation_rows != 0) {
    throw std::invalid_argument(
        "Channel count must be a multiple of the elevation rows");
  }
  azimuth_columns_ = channel_count_ / angle.elevation_rows;
  elevation_fft_size_ =
      angle.elevation_rows == 1 ? 1 : angle.elevation_fft_size;
  if (angle.azimuth_fft_size < azimuth_columns_ ||
      elevation_fft_size_ < angle.elevation_rows) {
    throw std::invalid_argument(
        "Angle FFT sizes cannot be smaller than the virtual array");
  }
  virtual_array_channels_.resize(channel_count_);
  std::iota(virtual_array_channels_.begin(), virtual_array_channels_.end(), 0);
  const auto virtual_position = [this](std::size_t channel) {
    const std::size_t rx = channel / config_.num_tx;
    const std::size_t tx = channel % config_.num_tx;
    return config_.rx_positions_m[rx] + config_.tx_positions_m[tx];
  };
  std::stable_sort(virtual_array_channels_.begin(),
                   virtual_array_channels_.end(),
                   [&virtual_position](std::size_t lhs, std::size_t rhs) {
                     const Vec3 left = virtual_position(lhs);
                     const Vec3 right = virtual_position(rhs);
                     if (left.z != right.z) {
                       return left.z < right.z;
                     }
                     return left.x < right.x;
                   });
}

void RadarSignalProcessor::build_windows() {
  fast_window_ = make_window(dsp_.window, config_.num_fast);
  slow_window_ = make_window(dsp_.window, config_.num_slow);
  const double fast_sum =
      std::accumulate(fast_window_.begin(), fast_window_.end(), 0.0);
  const double slow_sum =
      std::accumulate(slow_window_.begin(), slow_window_.end(), 0.0);
  power_scale_ = 1.0 / (fast_sum * fast_sum * slow_sum * slow_sum);
}

void RadarSignalProcessor::build_axes() {
  const double range_step =
      speed_of_light_m_per_s * config_.fs_hz /
      (2.0 * config_.slope_hz_per_s() * static_cast<double>(fft_fast_));
  const double velocity_step =
      config_.wavelength_m() / (2.0 * config_.effective_chirp_repetition_s() *
                                static_cast<double>(fft_slow_));

  nci_.num_range = num_range_;
  nci_.num_doppler = fft_slow_;
  nci_.range_axis_m.resize(num_range_);
  nci_.velocity_axis_m_per_s.resize(fft_slow_);
  nci_.power_w.assign(checked_product(num_range_, fft_slow_), 0.0);
  nci_.power_db.resize(nci_.power_w.size());

  for (std::size_t range = 0; range < num_range_; ++range) {
    nci_.range_axis_m[range] = static_cast<double>(range) * range_step;
  }
  for (std::size_t doppler = 0; doppler < fft_slow_; ++doppler) {
    const std::ptrdiff_t centered =
        to_signed(doppler) - to_signed(fft_slow_ / 2);
    nci_.velocity_axis_m_per_s[doppler] =
        static_cast<double>(centered) * velocity_step;
  }
}

void RadarSignalProcessor::load_time_signal() {
  time_signal_.assign(checked_product(fast_transform_count_, fft_fast_), {});
  for (std::size_t channel = 0; channel < channel_count_; ++channel) {
    for (std::size_t slow = 0; slow < config_.num_slow; ++slow) {
      copy_chirp_to_time_signal(channel, slow);
    }
  }
}

void RadarSignalProcessor::copy_chirp_to_time_signal(std::size_t channel,
                                                     std::size_t slow) {
  const std::size_t rx = channel / config_.num_tx;
  const std::size_t tx = channel % config_.num_tx;
  const std::size_t offset = (channel * config_.num_slow + slow) * fft_fast_;
  for (std::size_t fast = 0; fast < config_.num_fast; ++fast) {
    const auto sample = cube_(rx, tx, slow, fast);
    time_signal_[offset + fast] =
        std::complex<double>(sample.real(), sample.imag()) * fast_window_[fast];
  }
}

void RadarSignalProcessor::do_range_fft() {
  time_signal_ = fft_forward_batch(time_signal_, fft_fast_,
                                   fast_transform_count_, dsp_.compute_backend);
  fold_range_spectrum();
  release(time_signal_);
}

void RadarSignalProcessor::fold_range_spectrum() {
  range_fft_.assign(checked_product(slow_transform_count_, fft_slow_), {});
  for (std::size_t channel = 0; channel < channel_count_; ++channel) {
    for (std::size_t range = 0; range < num_range_; ++range) {
      const std::size_t offset = (channel * num_range_ + range) * fft_slow_;
      for (std::size_t slow = 0; slow < config_.num_slow; ++slow) {
        range_fft_[offset + slow] =
            folded_range_sample(channel, slow, range) * slow_window_[slow];
      }
    }
  }
}

std::complex<double>
RadarSignalProcessor::folded_range_sample(std::size_t channel, std::size_t slow,
                                          std::size_t range) const {
  const std::size_t offset = (channel * config_.num_slow + slow) * fft_fast_;
  std::complex<double> sample = time_signal_[offset + range];
  if (has_mirror_bin(range)) {
    sample += time_signal_[offset + fft_fast_ - range];
  }
  return sample;
}

bool RadarSignalProcessor::has_mirror_bin(std::size_t range) const {
  return range != 0 && range * 2 != fft_fast_;
}

void RadarSignalProcessor::do_doppler_fft() {
  doppler_fft_ = fft_forward_batch(range_fft_, fft_slow_, slow_transform_count_,
                                   dsp_.compute_backend);
  release(range_fft_);
}

void RadarSignalProcessor::create_nci_spectrum() {
  std::fill(nci_.power_w.begin(), nci_.power_w.end(), 0.0);
  for (std::size_t channel = 0; channel < channel_count_; ++channel) {
    accumulate_channel_power(channel);
  }
  convert_power_to_db();
}

void RadarSignalProcessor::accumulate_channel_power(std::size_t channel) {
  for (std::size_t range = 0; range < num_range_; ++range) {
    const std::size_t offset = (channel * num_range_ + range) * fft_slow_;
    for (std::size_t bin = 0; bin < fft_slow_; ++bin) {
      const std::size_t shifted = (bin + fft_slow_ / 2) % fft_slow_;
      nci_.power_w[cell_index(range, shifted)] +=
          std::norm(doppler_fft_[offset + bin]) * power_scale_;
    }
  }
}

void RadarSignalProcessor::convert_power_to_db() {
  std::transform(nci_.power_w.begin(), nci_.power_w.end(),
                 nci_.power_db.begin(), power_to_db);
}

void RadarSignalProcessor::gos_cfar() {
  cfar_noise_w_.assign(nci_.power_w.size(), 0.0);
  cfar_exceeded_.assign(nci_.power_w.size(), 0);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (std::ptrdiff_t range = 0; range < to_signed(num_range_); ++range) {
    evaluate_cfar_row(static_cast<std::size_t>(range));
  }
}

void RadarSignalProcessor::evaluate_cfar_row(std::size_t range) {
  std::vector<double> training_cells;
  for (std::size_t doppler = 0; doppler < fft_slow_; ++doppler) {
    collect_training_cells(range, doppler, training_cells);
    const std::size_t index = cell_index(range, doppler);
    const double noise_w = estimate_noise_gos(training_cells);
    cfar_noise_w_[index] = noise_w;
    cfar_exceeded_[index] =
        nci_.power_w[index] > noise_w * backend_.cfar.threshold_factor;
  }
}

void RadarSignalProcessor::collect_training_cells(
    std::size_t range, std::size_t doppler,
    std::vector<double> &training_cells) const {
  const CfarConfig &cfar = backend_.cfar;
  const std::ptrdiff_t guard_range = to_signed(cfar.guard_range);
  const std::ptrdiff_t guard_doppler = to_signed(cfar.guard_doppler);
  const std::ptrdiff_t reach_range = guard_range + to_signed(cfar.train_range);
  const std::ptrdiff_t reach_doppler =
      guard_doppler + to_signed(cfar.train_doppler);

  training_cells.clear();
  for (std::ptrdiff_t dr = -reach_range; dr <= reach_range; ++dr) {
    const std::ptrdiff_t neighbor_range = to_signed(range) + dr;
    if (neighbor_range < 0 || neighbor_range >= to_signed(num_range_)) {
      continue;
    }
    for (std::ptrdiff_t dd = -reach_doppler; dd <= reach_doppler; ++dd) {
      const bool is_guard_cell =
          std::abs(dr) <= guard_range && std::abs(dd) <= guard_doppler;
      if (is_guard_cell) {
        continue;
      }
      const std::size_t neighbor_doppler =
          wrap_doppler(to_signed(doppler) + dd);
      training_cells.push_back(nci_.power_w[cell_index(
          static_cast<std::size_t>(neighbor_range), neighbor_doppler)]);
    }
  }
}

double RadarSignalProcessor::estimate_noise_gos(
    std::vector<double> &training_cells) const {
  if (training_cells.empty()) {
    return std::numeric_limits<double>::infinity();
  }
  const auto count = static_cast<double>(training_cells.size());
  const auto low = static_cast<std::size_t>(
      std::floor(backend_.cfar.rank_low_fraction * count));
  const auto high = std::clamp(static_cast<std::size_t>(std::ceil(
                                   backend_.cfar.rank_high_fraction * count)),
                               low + 1, training_cells.size());
  std::nth_element(training_cells.begin(),
                   training_cells.begin() + static_cast<std::ptrdiff_t>(low),
                   training_cells.end());
  const double lower = training_cells[low];
  std::nth_element(training_cells.begin(),
                   training_cells.begin() +
                       static_cast<std::ptrdiff_t>(high - 1),
                   training_cells.end());
  const double upper = training_cells[high - 1];

  std::size_t below_lower = 0;
  std::size_t equal_lower = 0;
  std::size_t equal_upper = 0;
  std::size_t middle_count = 0;
  double middle_sum = 0.0;
  for (const double value : training_cells) {
    if (value < lower) {
      ++below_lower;
    } else if (value == lower) {
      ++equal_lower;
    } else if (value < upper) {
      ++middle_count;
      middle_sum += value;
    } else if (value == upper) {
      ++equal_upper;
    }
  }

  const std::size_t target_count = high - low;
  const auto interval_take = [](std::size_t below, std::size_t equal,
                                std::size_t low_rank, std::size_t high_rank) {
    const std::size_t take_before =
        std::clamp(low_rank - std::min(low_rank, below), std::size_t{0}, equal);
    const std::size_t take_through = std::clamp(
        high_rank - std::min(high_rank, below), std::size_t{0}, equal);
    return take_through - take_before;
  };
  const std::size_t lower_take =
      interval_take(below_lower, equal_lower, low, high);
  std::size_t upper_take = target_count - lower_take - middle_count;
  upper_take = std::min(upper_take, equal_upper);
  return (middle_sum + lower_take * lower + upper_take * upper) /
         static_cast<double>(target_count);
}

void RadarSignalProcessor::local_max_detection() {
  detections_.clear();
  const double relative_floor =
      backend_.cfar.doppler_sidelobe_rejection_db > 0.0
          ? std::pow(10.0, -backend_.cfar.doppler_sidelobe_rejection_db / 10.0)
          : 0.0;
  for (std::size_t range = 0; range < num_range_; ++range) {
    if (range == 0) {
      continue;
    }
    const std::size_t row_offset = cell_index(range, 0);
    const double row_peak = *std::max_element(
        nci_.power_w.begin() + static_cast<std::ptrdiff_t>(row_offset),
        nci_.power_w.begin() +
            static_cast<std::ptrdiff_t>(row_offset + fft_slow_));
    const double minimum_power = row_peak * relative_floor;
    for (std::size_t doppler = 0; doppler < fft_slow_; ++doppler) {
      const std::size_t index = cell_index(range, doppler);
      const bool is_detection = cfar_exceeded_[index] &&
                                nci_.power_w[index] >= minimum_power &&
                                is_local_maximum(range, doppler);
      if (is_detection) {
        detections_.push_back(make_detection(range, doppler));
      }
    }
  }
}

bool RadarSignalProcessor::is_local_maximum(std::size_t range,
                                            std::size_t doppler) const {
  const double center_power = nci_.power_w[cell_index(range, doppler)];
  for (std::ptrdiff_t dr = -1; dr <= 1; ++dr) {
    const std::ptrdiff_t neighbor_range = to_signed(range) + dr;
    if (neighbor_range < 0 || neighbor_range >= to_signed(num_range_)) {
      continue;
    }
    for (std::ptrdiff_t dd = -1; dd <= 1; ++dd) {
      if (dr == 0 && dd == 0) {
        continue;
      }
      const std::size_t neighbor_doppler =
          wrap_doppler(to_signed(doppler) + dd);
      const double neighbor_power = nci_.power_w[cell_index(
          static_cast<std::size_t>(neighbor_range), neighbor_doppler)];
      if (neighbor_power > center_power) {
        return false;
      }
    }
  }
  return true;
}

Detection RadarSignalProcessor::make_detection(std::size_t range,
                                               std::size_t doppler) const {
  const std::size_t index = cell_index(range, doppler);
  Detection detection;
  detection.range_bin = range;
  detection.doppler_bin = doppler;
  detection.power_w = nci_.power_w[index];
  detection.snr_db =
      power_to_db(detection.power_w) - power_to_db(cfar_noise_w_[index]);
  return detection;
}

void RadarSignalProcessor::dv_converter() {
  for (Detection &detection : detections_) {
    detection.range_m = nci_.range_axis_m[detection.range_bin];
    detection.velocity_m_per_s =
        nci_.velocity_axis_m_per_s[detection.doppler_bin];
  }
}

void RadarSignalProcessor::angle_estimation() {
  spatial_peaks_.clear();
  spatial_peaks_.reserve(detections_.size());
  std::transform(detections_.begin(), detections_.end(),
                 std::back_inserter(spatial_peaks_),
                 [this](const Detection &detection) {
                   return find_spatial_peak(detection);
                 });
  elevation_estimation();
  azimuth_estimation();
}

RadarSignalProcessor::SpatialPeak
RadarSignalProcessor::find_spatial_peak(const Detection &detection) const {
  const std::size_t columns = backend_.angle.azimuth_fft_size;
  const std::size_t rows = elevation_fft_size_;
  const ComplexVector spectrum =
      fft_forward_2d(gather_virtual_array(detection), rows, columns);
  const std::size_t peak = strongest_bin(spectrum);
  SpatialPeak spatial_peak;
  spatial_peak.azimuth_frequency =
      -signed_bin(peak % columns, columns) / static_cast<double>(columns);
  spatial_peak.elevation_frequency =
      -signed_bin(peak / columns, rows) / static_cast<double>(rows);
  return spatial_peak;
}

RadarSignalProcessor::ComplexVector
RadarSignalProcessor::gather_virtual_array(const Detection &detection) const {
  ComplexVector grid(elevation_fft_size_ * backend_.angle.azimuth_fft_size);
  const std::size_t doppler_bin = unshifted_doppler_bin(detection.doppler_bin);
  const double doppler_hz =
      2.0 * detection.velocity_m_per_s / config_.wavelength_m();
  for (std::size_t array_index = 0; array_index < channel_count_;
       ++array_index) {
    const std::size_t channel = virtual_array_channels_[array_index];
    const std::size_t row = array_index / azimuth_columns_;
    const std::size_t column = array_index % azimuth_columns_;
    const std::size_t tx = channel % config_.num_tx;
    const double tx_slot =
        config_.mimo_mode == MimoMode::Tdm ? static_cast<double>(tx) : 0.0;
    const double tx_phase = 2.0 * std::numbers::pi * doppler_hz * tx_slot *
                            config_.chirp_repetition_s;
    const std::size_t offset =
        (channel * num_range_ + detection.range_bin) * fft_slow_;
    grid[row * backend_.angle.azimuth_fft_size + column] =
        doppler_fft_[offset + doppler_bin] * std::polar(1.0, -tx_phase);
  }
  return grid;
}

void RadarSignalProcessor::elevation_estimation() {
  for (std::size_t index = 0; index < detections_.size(); ++index) {
    const double sine_elevation = spatial_peaks_[index].elevation_frequency /
                                  backend_.angle.elevation_spacing_wavelengths;
    detections_[index].elevation_rad =
        std::asin(std::clamp(sine_elevation, -1.0, 1.0));
  }
}

void RadarSignalProcessor::azimuth_estimation() {
  for (std::size_t index = 0; index < detections_.size(); ++index) {
    const double cosine_elevation =
        std::max(std::cos(detections_[index].elevation_rad), kMinCosine);
    const double sine_azimuth = spatial_peaks_[index].azimuth_frequency /
                                backend_.angle.azimuth_spacing_wavelengths /
                                cosine_elevation;
    detections_[index].azimuth_rad =
        std::asin(std::clamp(sine_azimuth, -1.0, 1.0));
  }
}

void RadarSignalProcessor::rcs_estimation() {
  for (Detection &detection : detections_) {
    const double range_m = std::max(detection.range_m, kMinRangeM);
    detection.rcs_dbsm = power_to_db(detection.power_w) +
                         40.0 * std::log10(range_m) +
                         backend_.rcs.calibration_db;
  }
}

void RadarSignalProcessor::point_cloud_creation() {
  point_cloud_.clear();
  point_cloud_.reserve(detections_.size());
  for (const Detection &detection : detections_) {
    PointCloudPoint point;
    const double ground_range_m =
        detection.range_m * std::cos(detection.elevation_rad);
    point.x_m = ground_range_m * std::sin(detection.azimuth_rad);
    point.y_m = ground_range_m * std::cos(detection.azimuth_rad);
    point.z_m = detection.range_m * std::sin(detection.elevation_rad);
    point.velocity_m_per_s = detection.velocity_m_per_s;
    point.rcs_dbsm = detection.rcs_dbsm;
    point.snr_db = detection.snr_db;
    point_cloud_.push_back(point);
  }
}

std::size_t RadarSignalProcessor::cell_index(std::size_t range,
                                             std::size_t doppler) const {
  return range * fft_slow_ + doppler;
}

std::size_t RadarSignalProcessor::wrap_doppler(std::ptrdiff_t doppler) const {
  const std::ptrdiff_t size = to_signed(fft_slow_);
  return static_cast<std::size_t>(((doppler % size) + size) % size);
}

std::size_t
RadarSignalProcessor::unshifted_doppler_bin(std::size_t shifted_bin) const {
  return (shifted_bin + fft_slow_ - fft_slow_ / 2) % fft_slow_;
}

RangeDopplerResult process_range_doppler(const RadarConfig &config,
                                         const RadarCube &cube, DspConfig dsp) {
  RadarSignalProcessor processor(config, cube, dsp);
  processor.run_frontend();
  return processor.nci_spectrum();
}

PointCloud process_point_cloud(const RadarConfig &config, const RadarCube &cube,
                               DspConfig dsp, const BackendConfig &backend) {
  RadarSignalProcessor processor(config, cube, dsp, backend);
  processor.run();
  return processor.point_cloud();
}

} // namespace radarsim