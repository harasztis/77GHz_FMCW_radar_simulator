#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace radarsim {

struct Vec3 {
  double x{};
  double y{};
  double z{};
};

Vec3 operator+(const Vec3 &lhs, const Vec3 &rhs);
Vec3 operator-(const Vec3 &lhs, const Vec3 &rhs);
Vec3 operator*(const Vec3 &value, double scale);
double dot(const Vec3 &lhs, const Vec3 &rhs);
double norm(const Vec3 &value);

enum class MimoMode { SingleTx, Tdm };

struct ValidationReport {
  std::vector<std::string> errors;
  std::vector<std::string> warnings;
  explicit operator bool() const { return errors.empty(); }
};

struct RadarConfig {
  double f0_hz{77.0e9};
  double bandwidth_hz{1.0e9};
  double chirp_time_s{50.0e-6};
  double chirp_repetition_s{60.0e-6};
  double frame_period_s{70.0e-3};
  double fs_hz{10.0e6};
  std::size_t num_fast{256};
  std::size_t num_slow{128};
  std::size_t num_tx{3};
  std::size_t num_rx{4};
  std::vector<Vec3> tx_positions_m{
      {0.0, 0.0, 0.0}, {0.007792, 0.0, 0.0}, {0.015584, 0.0, 0.0}};
  std::vector<Vec3> rx_positions_m{{0.0, 0.0, 0.0},
                                   {0.001948, 0.0, 0.0},
                                   {0.003896, 0.0, 0.0},
                                   {0.005844, 0.0, 0.0}};
  MimoMode mimo_mode{MimoMode::Tdm};
  double tx_power_w{0.01};
  double tx_gain_linear{10.0};
  double rx_gain_linear{10.0};
  double noise_figure_db{5.0};
  double noise_temperature_k{290.0};
  double if_cutoff_hz{5.0e6};
  unsigned adc_bits{0};
  double adc_full_scale_power_w{1.0};
  std::uint64_t rng_seed{0x77FC'0001ULL};
  bool enable_noise{true};
  std::size_t solver_max_iterations{12};
  double solver_tolerance_s{1.0e-15};

  [[nodiscard]] double slope_hz_per_s() const;
  [[nodiscard]] double wavelength_m() const;
  [[nodiscard]] double range_resolution_m() const;
  [[nodiscard]] double max_range_m() const;
  [[nodiscard]] double effective_chirp_repetition_s() const;
  [[nodiscard]] double frame_duration_s() const;
  [[nodiscard]] double frame_start_time_s(std::size_t frame_index) const;
  [[nodiscard]] double velocity_resolution_m_per_s() const;
  [[nodiscard]] double max_unambiguous_velocity_m_per_s() const;
  [[nodiscard]] double noise_power_w() const;
  [[nodiscard]] ValidationReport validate() const;
};

} // namespace radarsim