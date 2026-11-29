#include "radarsim.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>

namespace radarsim {
namespace {

Vec3 target_position(const Target &target, double time_s,
                     double frame_start_s) {
  return target.position_m + target.velocity_m_per_s * (time_s - frame_start_s);
}

bool finite(const Vec3 &value) {
  return std::isfinite(value.x) && std::isfinite(value.y) &&
         std::isfinite(value.z);
}

std::size_t checked_cube_size(std::size_t rx, std::size_t tx, std::size_t slow,
                              std::size_t fast) {
  std::size_t size = 1;
  for (const std::size_t dimension : {rx, tx, slow, fast}) {
    if (dimension != 0 &&
        size > std::numeric_limits<std::size_t>::max() / dimension) {
      throw std::length_error("RadarCube dimensions overflow addressable size");
    }
    size *= dimension;
  }
  return size;
}

struct PathState {
  double tau_s{};
  double tx_range_m{};
  double rx_range_m{};
};

PathState path_state(const Target &target, const Vec3 &tx, const Vec3 &rx,
                     double receive_time, double frame_start,
                     const RadarConfig &config) {
  const double reflection_time = solve_reflection_time_fixed_point(
      target, rx, receive_time, frame_start, config.solver_tolerance_s,
      config.solver_max_iterations);
  const Vec3 reflection_position =
      target_position(target, reflection_time, frame_start);
  const double rx_range = norm(reflection_position - rx);
  const double tx_range = norm(reflection_position - tx);
  return {receive_time - reflection_time + tx_range / speed_of_light_m_per_s,
          tx_range, rx_range};
}

double return_amplitude(const RadarConfig &config, const Target &target,
                        const PathState &path) {
  if (target.rcs_m2 == 0.0 || path.tx_range_m == 0.0 ||
      path.rx_range_m == 0.0) {
    return 0.0;
  }
  const double lambda = config.wavelength_m();
  const double numerator = config.tx_power_w * config.tx_gain_linear *
                           config.rx_gain_linear * lambda * lambda *
                           target.rcs_m2;
  const double denominator = std::pow(4.0 * std::numbers::pi, 3) *
                             path.tx_range_m * path.tx_range_m *
                             path.rx_range_m * path.rx_range_m;
  return std::sqrt(numerator / denominator);
}

double beat_phase(const RadarConfig &config, double tau_s,
                  double chirp_time_s) {
  const double cycles = config.f0_hz * tau_s +
                        config.slope_hz_per_s() * chirp_time_s * tau_s -
                        0.5 * config.slope_hz_per_s() * tau_s * tau_s;
  return 2.0 * std::numbers::pi * std::remainder(cycles, 1.0);
}

void add_receiver_noise_and_filter(const RadarConfig &config, RadarCube &output,
                                   double frame_start) {
  const double alpha =
      config.if_cutoff_hz > 0.0 && config.if_cutoff_hz < config.fs_hz / 2.0
          ? 1.0 - std::exp(-2.0 * std::numbers::pi * config.if_cutoff_hz /
                           config.fs_hz)
          : 1.0;
  std::mt19937_64 rng(config.rng_seed ^
                      std::bit_cast<std::uint64_t>(frame_start));
  const double component_sigma = std::sqrt(config.noise_power_w() / 2.0);
  std::normal_distribution<double> gaussian(0.0, component_sigma);
  const double adc_peak = std::sqrt(config.adc_full_scale_power_w / 2.0);
  const double adc_levels =
      config.adc_bits == 0 ? 0.0
                           : std::ldexp(1.0, static_cast<int>(config.adc_bits));
  const double adc_step = adc_levels == 0.0 ? 0.0 : 2.0 * adc_peak / adc_levels;

  for (std::size_t rx = 0; rx < config.num_rx; ++rx) {
    for (std::size_t tx = 0; tx < config.num_tx; ++tx) {
      for (std::size_t slow = 0; slow < config.num_slow; ++slow) {
        std::complex<double> filtered{};
        for (std::size_t fast = 0; fast < config.num_fast; ++fast) {
          auto &sample = output(rx, tx, slow, fast);
          std::complex<double> value(sample.real(), sample.imag());
          filtered += alpha * (value - filtered);
          value = filtered;
          if (config.enable_noise) {
            value += std::complex<double>(gaussian(rng), gaussian(rng));
          }
          if (config.adc_bits != 0) {
            const auto quantize = [adc_step, adc_peak](double component) {
              if (adc_step >= 2.0 * adc_peak) {
                return component >= 0.0 ? adc_peak : -adc_peak;
              }
              return std::clamp(std::nearbyint(component / adc_step) * adc_step,
                                -adc_peak, adc_peak - adc_step);
            };
            value = {quantize(value.real()), quantize(value.imag())};
          }
          sample = {static_cast<float>(value.real()),
                    static_cast<float>(value.imag())};
        }
      }
    }
  }
}

void generate_impl(const RadarConfig &config, std::span<const Target> targets,
                   double frame_start, RadarCube &output, bool fast) {
  const ValidationReport report = config.validate();
  if (!report) {
    throw std::invalid_argument(report.errors.front());
  }
  if (output.num_rx() != config.num_rx || output.num_tx() != config.num_tx ||
      output.num_slow() != config.num_slow ||
      output.num_fast() != config.num_fast) {
    throw std::invalid_argument(
        "RadarCube dimensions do not match RadarConfig");
  }
  if (!std::isfinite(frame_start)) {
    throw std::invalid_argument("Frame start time must be finite");
  }
  const bool has_invalid_target =
      std::any_of(targets.begin(), targets.end(), [](const Target &target) {
        return !finite(target.position_m) || !finite(target.velocity_m_per_s) ||
               !(target.rcs_m2 >= 0.0) ||
               norm(target.velocity_m_per_s) >= speed_of_light_m_per_s;
      });
  if (has_invalid_target) {
    throw std::invalid_argument("Target position, velocity, or RCS is invalid");
  }
  std::fill(output.samples().begin(), output.samples().end(),
            std::complex<float>{});

  const double sample_period = 1.0 / config.fs_hz;
  const std::size_t active_txs =
      config.mimo_mode == MimoMode::SingleTx ? 1 : config.num_tx;
#if defined(_OPENMP)
#pragma omp parallel for collapse(3) schedule(static) if (fast)
#endif
  for (std::int64_t rx_i = 0; rx_i < static_cast<std::int64_t>(config.num_rx);
       ++rx_i) {
    for (std::int64_t tx_i = 0; tx_i < static_cast<std::int64_t>(active_txs);
         ++tx_i) {
      for (std::int64_t slow_i = 0;
           slow_i < static_cast<std::int64_t>(config.num_slow); ++slow_i) {
        const auto rx = static_cast<std::size_t>(rx_i);
        const auto tx = static_cast<std::size_t>(tx_i);
        const auto slow = static_cast<std::size_t>(slow_i);
        const double tx_slot =
            config.mimo_mode == MimoMode::Tdm ? static_cast<double>(tx) : 0.0;
        const double chirp_start =
            frame_start + (static_cast<double>(slow * active_txs) + tx_slot) *
                              config.chirp_repetition_s;
        const Vec3 tx_position = config.tx_positions_m[tx];
        const Vec3 rx_position = config.rx_positions_m[rx];
        for (const Target &target : targets) {
          if (fast) {
            const PathState first =
                path_state(target, tx_position, rx_position, chirp_start,
                           frame_start, config);
            const PathState next =
                path_state(target, tx_position, rx_position,
                           chirp_start + sample_period, frame_start, config);
            const double tau_rate = (next.tau_s - first.tau_s) / sample_period;
            const double amplitude = return_amplitude(config, target, first);
            const double initial_phase = beat_phase(config, first.tau_s, 0.0);
            const double next_phase =
                beat_phase(config, next.tau_s, sample_period);
            const double phase_increment = std::remainder(
                next_phase - initial_phase, 2.0 * std::numbers::pi);
            const double delay_step = tau_rate * sample_period;
            const double phase_increment_step = std::remainder(
                4.0 * std::numbers::pi * config.slope_hz_per_s() *
                    (sample_period * delay_step -
                     0.5 * delay_step * delay_step),
                2.0 * std::numbers::pi);
            const std::complex<double> phase_step =
                std::polar(1.0, phase_increment);
            const std::complex<double> phase_step_step =
                std::polar(1.0, phase_increment_step);
            std::complex<double> phasor = std::polar(1.0, initial_phase);
            std::complex<double> step = phase_step;
            for (std::size_t fast_index = 0; fast_index < config.num_fast;
                 ++fast_index) {
              auto &sample = output(rx, tx, slow, fast_index);
              sample += std::complex<float>(
                  static_cast<float>(amplitude * phasor.real()),
                  static_cast<float>(amplitude * phasor.imag()));
              phasor *= step;
              step *= phase_step_step;
            }
          } else {
            for (std::size_t fast_index = 0; fast_index < config.num_fast;
                 ++fast_index) {
              const double local_time =
                  static_cast<double>(fast_index) * sample_period;
              const double receive_time = chirp_start + local_time;
              const PathState path =
                  path_state(target, tx_position, rx_position, receive_time,
                             frame_start, config);
              const double phase = beat_phase(config, path.tau_s, local_time);
              const double amplitude = return_amplitude(config, target, path);
              auto &sample = output(rx, tx, slow, fast_index);
              sample += std::complex<float>(
                  static_cast<float>(amplitude * std::cos(phase)),
                  static_cast<float>(amplitude * std::sin(phase)));
            }
          }
        }
      }
    }
  }
  add_receiver_noise_and_filter(config, output, frame_start);
}

} // namespace

Vec3 operator+(const Vec3 &lhs, const Vec3 &rhs) {
  return {lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z};
}
Vec3 operator-(const Vec3 &lhs, const Vec3 &rhs) {
  return {lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z};
}
Vec3 operator*(const Vec3 &value, double scale) {
  return {value.x * scale, value.y * scale, value.z * scale};
}
double dot(const Vec3 &lhs, const Vec3 &rhs) {
  return lhs.x * rhs.x + lhs.y * rhs.y + lhs.z * rhs.z;
}
double norm(const Vec3 &value) { return std::sqrt(dot(value, value)); }

double RadarConfig::slope_hz_per_s() const {
  return bandwidth_hz / chirp_time_s;
}
double RadarConfig::wavelength_m() const {
  return speed_of_light_m_per_s / f0_hz;
}
double RadarConfig::range_resolution_m() const {
  return speed_of_light_m_per_s / (2.0 * bandwidth_hz);
}
double RadarConfig::max_range_m() const {
  return speed_of_light_m_per_s * (fs_hz / 2.0) / (2.0 * slope_hz_per_s());
}
double RadarConfig::effective_chirp_repetition_s() const {
  return chirp_repetition_s *
         (mimo_mode == MimoMode::Tdm ? static_cast<double>(num_tx) : 1.0);
}
double RadarConfig::frame_duration_s() const {
  return static_cast<double>(num_slow) * effective_chirp_repetition_s();
}
double RadarConfig::frame_start_time_s(std::size_t frame_index) const {
  const double start_time = static_cast<double>(frame_index) * frame_period_s;
  if (!std::isfinite(start_time)) {
    throw std::overflow_error("Frame start time is not finite");
  }
  return start_time;
}
double RadarConfig::velocity_resolution_m_per_s() const {
  return wavelength_m() /
         (2.0 * effective_chirp_repetition_s() * static_cast<double>(num_slow));
}
double RadarConfig::max_unambiguous_velocity_m_per_s() const {
  return wavelength_m() / (4.0 * effective_chirp_repetition_s());
}
double RadarConfig::noise_power_w() const {
  const double noise_bandwidth =
      if_cutoff_hz > 0.0 && if_cutoff_hz < fs_hz / 2.0 ? 2.0 * if_cutoff_hz
                                                       : fs_hz;
  return boltzmann_j_per_k * noise_temperature_k * noise_bandwidth *
         std::pow(10.0, noise_figure_db / 10.0);
}

ValidationReport RadarConfig::validate() const {
  ValidationReport report;
  if (!(f0_hz > 0.0) || !(bandwidth_hz > 0.0) || !(chirp_time_s > 0.0) ||
      !(chirp_repetition_s > 0.0) || !(fs_hz > 0.0)) {
    report.errors.emplace_back("Radar frequencies and times must be positive");
  }
  if (!(frame_period_s > 0.0) || !std::isfinite(frame_period_s)) {
    report.errors.emplace_back("Frame period must be positive and finite");
  } else if (frame_period_s < frame_duration_s()) {
    report.errors.emplace_back(
        "Frame period must be at least the acquisition duration");
  }
  if (num_fast == 0 || num_slow == 0 || num_tx == 0 || num_rx == 0) {
    report.errors.emplace_back(
        "Radar sample and antenna dimensions must be nonzero");
  }
  if (chirp_repetition_s < chirp_time_s) {
    report.errors.emplace_back(
        "chirp_repetition_s must include at least chirp_time_s");
  }
  if (tx_positions_m.size() != num_tx || rx_positions_m.size() != num_rx) {
    report.errors.emplace_back(
        "Antenna position counts must match num_tx/num_rx");
  }
  if (!(tx_power_w >= 0.0) || !(tx_gain_linear >= 0.0) ||
      !(rx_gain_linear >= 0.0) || !(noise_temperature_k > 0.0) ||
      !(adc_full_scale_power_w > 0.0) || !(if_cutoff_hz >= 0.0) ||
      !(noise_figure_db >= 0.0)) {
    report.errors.emplace_back(
        "Power, gain, temperature, and ADC scale are invalid");
  }
  if (solver_max_iterations == 0 || !(solver_tolerance_s > 0.0)) {
    report.errors.emplace_back(
        "Retarded-time solver controls must be positive");
  }
  if (num_fast > 0 && fs_hz > 0.0 && chirp_time_s > 0.0 &&
      static_cast<double>(num_fast) / fs_hz > chirp_time_s) {
    report.warnings.emplace_back(
        "Fast-time samples extend beyond the chirp ramp");
  }
  if (if_cutoff_hz > fs_hz / 2.0) {
    report.warnings.emplace_back(
        "IF cutoff exceeds Nyquist; filtering is bypassed");
  }
  if (adc_bits > 24) {
    report.errors.emplace_back("ADC resolution must be between 0 and 24 bits");
  }
  if (tx_positions_m.size() == num_tx && rx_positions_m.size() == num_rx) {
    if (!std::all_of(tx_positions_m.begin(), tx_positions_m.end(), finite) ||
        !std::all_of(rx_positions_m.begin(), rx_positions_m.end(), finite)) {
      report.errors.emplace_back("Antenna positions must be finite");
    }
  }
  return report;
}

double solve_reflection_time_fixed_point(const Target &target, const Vec3 &rx,
                                         double receive_time,
                                         double frame_start, double tolerance,
                                         std::size_t max_iterations) {
  if (!(tolerance > 0.0) || max_iterations == 0) {
    throw std::invalid_argument(
        "Retarded-time solver controls must be positive");
  }
  double reflection_time =
      receive_time -
      norm(target_position(target, receive_time, frame_start) - rx) /
          speed_of_light_m_per_s;
  for (std::size_t iteration = 0; iteration < max_iterations; ++iteration) {
    const double time_scale =
        std::max({1.0, std::abs(receive_time), std::abs(reflection_time)});
    const double effective_tolerance = std::max(
        tolerance, std::numeric_limits<double>::epsilon() * time_scale);
    const double next =
        receive_time -
        norm(target_position(target, reflection_time, frame_start) - rx) /
            speed_of_light_m_per_s;
    if (std::abs(next - reflection_time) <= effective_tolerance) {
      return next;
    }
    reflection_time = next;
  }
  throw std::runtime_error("Retarded reflection-time solver did not converge");
}

double solve_reflection_time_closed_form(const Target &target, const Vec3 &rx,
                                         double receive_time,
                                         double frame_start) {
  const Vec3 relative_position =
      target_position(target, receive_time, frame_start) - rx;
  const Vec3 velocity = target.velocity_m_per_s;
  const double c = speed_of_light_m_per_s;
  const double a = c * c - dot(velocity, velocity);
  const double b = dot(relative_position, velocity);
  const double range_squared = dot(relative_position, relative_position);
  if (range_squared == 0.0) {
    return receive_time;
  }
  if (!(a > 0.0)) {
    throw std::invalid_argument(
        "Target speed must be below the speed of light");
  }
  const double discriminant = b * b + a * range_squared;
  const double root = std::sqrt(discriminant);
  const double lookback =
      b >= 0.0 ? range_squared / (root + b) : (root - b) / a;
  return receive_time - lookback;
}

RadarCube::RadarCube(std::size_t rx, std::size_t tx, std::size_t slow,
                     std::size_t fast)
    : num_rx_(rx), num_tx_(tx), num_slow_(slow), num_fast_(fast),
      samples_(checked_cube_size(rx, tx, slow, fast)) {}

std::complex<float> &RadarCube::operator()(std::size_t rx, std::size_t tx,
                                           std::size_t slow, std::size_t fast) {
  if (rx >= num_rx_ || tx >= num_tx_ || slow >= num_slow_ ||
      fast >= num_fast_) {
    throw std::out_of_range("RadarCube index is outside its dimensions");
  }
  return samples_.at((((rx * num_tx_ + tx) * num_slow_ + slow) * num_fast_) +
                     fast);
}
const std::complex<float> &RadarCube::operator()(std::size_t rx, std::size_t tx,
                                                 std::size_t slow,
                                                 std::size_t fast) const {
  if (rx >= num_rx_ || tx >= num_tx_ || slow >= num_slow_ ||
      fast >= num_fast_) {
    throw std::out_of_range("RadarCube index is outside its dimensions");
  }
  return samples_.at((((rx * num_tx_ + tx) * num_slow_ + slow) * num_fast_) +
                     fast);
}

void RetardedPointModel::generate(const RadarConfig &config,
                                  std::span<const Target> targets,
                                  double frame_start, RadarCube &output) {
  generate_impl(config, targets, frame_start, output, false);
}
void FastEngine::generate(const RadarConfig &config,
                          std::span<const Target> targets, double frame_start,
                          RadarCube &output) {
  generate_impl(config, targets, frame_start, output, true);
}

std::unique_ptr<IPropagationModel> make_engine(bool fast) {
  if (fast) {
    return std::make_unique<FastEngine>();
  }
  return std::make_unique<RetardedPointModel>();
}

} // namespace radarsim