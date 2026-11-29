#pragma once

#include "modulation.hpp"

#include <complex>
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace radarsim {

inline constexpr double speed_of_light_m_per_s = 299'792'458.0;
inline constexpr double boltzmann_j_per_k = 1.380649e-23;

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
enum class ComputeBackend { CPU, GPU };

struct DspConfig {
  WindowFunction window{WindowFunction::Rectangular};
  ComputeBackend compute_backend{ComputeBackend::CPU};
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
[[nodiscard]] bool compute_backend_available(ComputeBackend backend) noexcept;

std::unique_ptr<IPropagationModel> make_engine(bool fast);

} // namespace radarsim