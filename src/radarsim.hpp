#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace radarsim {

inline constexpr double speed_of_light_m_per_s = 299'792'458.0;
inline constexpr double boltzmann_j_per_k = 1.380649e-23;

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
  [[nodiscard]] double velocity_resolution_m_per_s() const;
  [[nodiscard]] double max_unambiguous_velocity_m_per_s() const;
  [[nodiscard]] double noise_power_w() const;
  [[nodiscard]] ValidationReport validate() const;
};

struct Target {
  Vec3 position_m{};
  Vec3 velocity_m_per_s{};
  double rcs_m2{1.0};
};

double solve_reflection_time_fixed_point(
    const Target &target, const Vec3 &rx_position_m, double receive_time_s,
    double frame_start_s, double tolerance_s, std::size_t max_iterations);
double solve_reflection_time_closed_form(const Target &target,
                                         const Vec3 &rx_position_m,
                                         double receive_time_s,
                                         double frame_start_s);

class RadarCube {
public:
  RadarCube() = default;
  RadarCube(std::size_t num_rx, std::size_t num_tx, std::size_t num_slow,
            std::size_t num_fast);

  [[nodiscard]] std::size_t num_rx() const { return num_rx_; }
  [[nodiscard]] std::size_t num_tx() const { return num_tx_; }
  [[nodiscard]] std::size_t num_slow() const { return num_slow_; }
  [[nodiscard]] std::size_t num_fast() const { return num_fast_; }
  [[nodiscard]] std::size_t size() const { return samples_.size(); }
  std::complex<float> &operator()(std::size_t rx, std::size_t tx,
                                  std::size_t slow, std::size_t fast);
  const std::complex<float> &operator()(std::size_t rx, std::size_t tx,
                                        std::size_t slow,
                                        std::size_t fast) const;
  [[nodiscard]] std::span<std::complex<float>> samples() { return samples_; }
  [[nodiscard]] std::span<const std::complex<float>> samples() const {
    return samples_;
  }

private:
  std::size_t num_rx_{};
  std::size_t num_tx_{};
  std::size_t num_slow_{};
  std::size_t num_fast_{};
  std::vector<std::complex<float>> samples_;
};

class IPropagationModel {
public:
  virtual ~IPropagationModel() = default;
  virtual void generate(const RadarConfig &config,
                        std::span<const Target> targets, double t_frame_start_s,
                        RadarCube &output) = 0;
};

class RetardedPointModel final : public IPropagationModel {
public:
  void generate(const RadarConfig &config, std::span<const Target> targets,
                double t_frame_start_s, RadarCube &output) override;
};

using ReferenceEngine = RetardedPointModel;

class FastEngine final : public IPropagationModel {
public:
  void generate(const RadarConfig &config, std::span<const Target> targets,
                double t_frame_start_s, RadarCube &output) override;
};

enum class WindowFunction { Rectangular, Hann, BlackmanHarris };

struct DspConfig {
  WindowFunction window{WindowFunction::Rectangular};
  std::size_t fft_fast{};
  std::size_t fft_slow{};
};

struct RangeDopplerResult {
  std::size_t num_range{};
  std::size_t num_doppler{};
  std::vector<double> range_axis_m;
  std::vector<double> velocity_axis_m_per_s;
  std::vector<double> power_w;
  std::vector<double> power_db;

  [[nodiscard]] double power(std::size_t range, std::size_t doppler) const;
  [[nodiscard]] double db(std::size_t range, std::size_t doppler) const;
};

RangeDopplerResult process_range_doppler(const RadarConfig &config,
                                         const RadarCube &cube,
                                         DspConfig dsp = {});

std::unique_ptr<IPropagationModel> make_engine(bool fast);

} // namespace radarsim