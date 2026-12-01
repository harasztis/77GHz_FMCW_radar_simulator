#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "dsp.hpp"
#include "radarsim.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <span>
#include <vector>

namespace {

radarsim::RadarConfig test_config() {
  radarsim::RadarConfig config;
  config.num_tx = 1;
  config.num_rx = 1;
  config.tx_positions_m = {{0.0, 0.0, 0.0}};
  config.rx_positions_m = {{0.0, 0.0, 0.0}};
  config.num_fast = 256;
  config.num_slow = 64;
  config.enable_noise = false;
  config.if_cutoff_hz = config.fs_hz / 2.0;
  return config;
}

std::pair<std::size_t, std::size_t>
peak_of(const radarsim::RangeDopplerResult &result) {
  std::size_t best_range = 0;
  std::size_t best_doppler = 0;
  for (std::size_t range = 0; range < result.num_range; ++range) {
    for (std::size_t doppler = 0; doppler < result.num_doppler; ++doppler) {
      if (result.power(range, doppler) >
          result.power(best_range, best_doppler)) {
        best_range = range;
        best_doppler = doppler;
      }
    }
  }
  return {best_range, best_doppler};
}

double mean_power(const radarsim::RadarCube &cube) {
  double sum = 0.0;
  for (const auto sample : cube.samples()) {
    sum += static_cast<double>(std::norm(sample));
  }
  return sum / static_cast<double>(cube.size());
}

radarsim::RadarCube make_stop_hop_cube(const radarsim::RadarConfig &config,
                                       const radarsim::Target &target) {
  radarsim::RadarCube cube(config.num_rx, config.num_tx, config.num_slow,
                           config.num_fast);
  const double lambda = config.wavelength_m();
  const double amplitude =
      std::sqrt(config.tx_power_w * config.tx_gain_linear *
                config.rx_gain_linear * lambda * lambda * target.rcs_m2 /
                (std::pow(4.0 * std::numbers::pi, 3) * std::pow(20.0, 4)));
  for (std::size_t slow = 0; slow < config.num_slow; ++slow) {
    const double time = static_cast<double>(slow) * config.chirp_repetition_s;
    const double range = target.position_m.x + target.velocity_m_per_s.x * time;
    const double tau = 2.0 * range / radarsim::speed_of_light_m_per_s;
    for (std::size_t fast = 0; fast < config.num_fast; ++fast) {
      const double local_time = static_cast<double>(fast) / config.fs_hz;
      const double cycles = config.f0_hz * tau +
                            config.slope_hz_per_s() * local_time * tau -
                            0.5 * config.slope_hz_per_s() * tau * tau;
      const double phase = 2.0 * std::numbers::pi * std::remainder(cycles, 1.0);
      cube(0, 0, slow,
           fast) = {static_cast<float>(amplitude * std::cos(phase)),
                    static_cast<float>(amplitude * std::sin(phase))};
    }
  }
  return cube;
}

} // namespace

TEST_CASE("configuration derives physical limits and validates dimensions") {
  const auto config = test_config();
  CHECK(config.validate());
  CHECK(config.range_resolution_m() == doctest::Approx(0.149896).epsilon(1e-4));
  CHECK(config.max_range_m() == doctest::Approx(37.474).epsilon(1e-4));

  auto invalid = config;
  invalid.chirp_repetition_s = invalid.chirp_time_s / 2.0;
  CHECK_FALSE(invalid.validate());

  radarsim::RadarConfig tdm_config;
  CHECK(tdm_config.frame_duration_s() == doctest::Approx(0.02304));
  CHECK(tdm_config.frame_period_s == doctest::Approx(0.070));
  CHECK(tdm_config.frame_start_time_s(1) == doctest::Approx(0.070));
  tdm_config.mimo_mode = radarsim::MimoMode::SingleTx;
  CHECK(tdm_config.frame_duration_s() == doctest::Approx(0.00768));

  auto short_frame_period = tdm_config;
  short_frame_period.frame_period_s = 0.001;
  CHECK_FALSE(short_frame_period.validate());
}

TEST_CASE("FFT backend selection uses CPU or reports unavailable GPU") {
  CHECK(radarsim::compute_backend_available(radarsim::ComputeBackend::CPU));
  auto config = test_config();
  config.num_rx = 2;
  config.num_tx = 2;
  config.rx_positions_m = {{0.0, 0.0, 0.0}, {0.001948, 0.0, 0.0}};
  config.tx_positions_m = {{0.0, 0.0, 0.0}, {0.007792, 0.0, 0.0}};
  radarsim::RadarCube cube(config.num_rx, config.num_tx, config.num_slow,
                           config.num_fast);
  for (std::size_t rx = 0; rx < config.num_rx; ++rx) {
    for (std::size_t tx = 0; tx < config.num_tx; ++tx) {
      for (std::size_t slow = 0; slow < config.num_slow; ++slow) {
        for (std::size_t fast = 0; fast < config.num_fast; ++fast) {
          const double phase = 0.1 * static_cast<double>(fast) +
                               0.03 * static_cast<double>(slow) +
                               0.17 * static_cast<double>(rx) +
                               0.29 * static_cast<double>(tx);
          const double amplitude = 1.0 + 0.2 * static_cast<double>(rx) +
                                   0.1 * static_cast<double>(tx);
          cube(rx, tx, slow,
               fast) = {static_cast<float>(amplitude * std::cos(phase)),
                        static_cast<float>(amplitude * std::sin(phase))};
        }
      }
    }
  }

  radarsim::DspConfig cpu_dsp;
  const auto cpu_result =
      radarsim::process_range_doppler(config, cube, cpu_dsp);
  radarsim::DspConfig gpu_dsp;
  gpu_dsp.compute_backend = radarsim::ComputeBackend::GPU;
  if (radarsim::compute_backend_available(radarsim::ComputeBackend::GPU)) {
    const auto gpu_result =
        radarsim::process_range_doppler(config, cube, gpu_dsp);
    REQUIRE(gpu_result.power_w.size() == cpu_result.power_w.size());
    double max_error = 0.0;
    double max_power = 0.0;
    for (std::size_t index = 0; index < cpu_result.power_w.size(); ++index) {
      max_error = std::max(max_error, std::abs(gpu_result.power_w[index] -
                                               cpu_result.power_w[index]));
      max_power = std::max(max_power, cpu_result.power_w[index]);
    }
    CHECK(max_error / max_power < 1.0e-10);
  } else {
    CHECK_THROWS(radarsim::process_range_doppler(config, cube, gpu_dsp));
  }
}

TEST_CASE("NCI sums power from every virtual channel") {
  auto config = test_config();
  config.num_rx = 2;
  config.num_tx = 2;
  config.rx_positions_m = {{0.0, 0.0, 0.0}, {0.001948, 0.0, 0.0}};
  config.tx_positions_m = {{0.0, 0.0, 0.0}, {0.007792, 0.0, 0.0}};
  radarsim::RadarCube cube(config.num_rx, config.num_tx, config.num_slow,
                           config.num_fast);
  radarsim::FastEngine engine;
  const std::array<radarsim::Target, 2> targets{
      {{{12.0, 1.0, 0.0}, {-2.0, 0.0, 0.0}, 1.0},
       {{24.0, -2.0, 0.0}, {3.0, 0.0, 0.0}, 0.5}}};
  engine.generate(config, targets, 0.0, cube);
  const auto combined = radarsim::process_range_doppler(config, cube);

  std::vector<double> summed_power(combined.power_w.size(), 0.0);
  for (std::size_t rx = 0; rx < config.num_rx; ++rx) {
    for (std::size_t tx = 0; tx < config.num_tx; ++tx) {
      auto single_config = config;
      single_config.num_rx = 1;
      single_config.num_tx = 1;
      single_config.rx_positions_m = {config.rx_positions_m[rx]};
      single_config.tx_positions_m = {config.tx_positions_m[tx]};
      radarsim::RadarCube single_cube(1, 1, config.num_slow, config.num_fast);
      for (std::size_t slow = 0; slow < config.num_slow; ++slow) {
        for (std::size_t fast = 0; fast < config.num_fast; ++fast) {
          single_cube(0, 0, slow, fast) = cube(rx, tx, slow, fast);
        }
      }
      const auto single =
          radarsim::process_range_doppler(single_config, single_cube);
      for (std::size_t index = 0; index < summed_power.size(); ++index) {
        summed_power[index] += single.power_w[index];
      }
    }
  }
  REQUIRE(summed_power.size() == combined.power_w.size());
  for (std::size_t index = 0; index < summed_power.size(); ++index) {
    CHECK(combined.power_w[index] ==
          doctest::Approx(summed_power[index]).epsilon(1e-12));
  }
}

TEST_CASE("RadarSignalProcessor produces detections and a point cloud") {
  auto config = test_config();
  radarsim::RadarCube cube(config.num_rx, config.num_tx, config.num_slow,
                           config.num_fast);
  radarsim::FastEngine engine;
  const radarsim::Target target{{12.0, 1.0, 0.0}, {-2.0, 0.0, 0.0}, 1.0};
  engine.generate(config, std::span(&target, 1), 0.0, cube);

  radarsim::RadarSignalProcessor processor(config, cube, {});
  processor.run();

  CHECK(processor.nci_spectrum().num_range > 0);
  CHECK(processor.nci_spectrum().num_doppler == config.num_slow);
  CHECK(processor.detections().size() == processor.point_cloud().size());

  const auto point_cloud = radarsim::process_point_cloud(config, cube);
  CHECK(point_cloud.size() == processor.point_cloud().size());
  for (const auto &point : point_cloud) {
    CHECK(std::isfinite(point.x_m));
    CHECK(std::isfinite(point.y_m));
    CHECK(std::isfinite(point.z_m));
  }
}

TEST_CASE("RadarSignalProcessor excludes the zero-range DC bin") {
  const auto config = test_config();
  radarsim::RadarCube cube(config.num_rx, config.num_tx, config.num_slow,
                           config.num_fast);
  std::fill(cube.samples().begin(), cube.samples().end(),
            std::complex<float>{1.0F, 0.0F});

  radarsim::RadarSignalProcessor processor(config, cube, {});
  processor.run();

  CHECK(processor.detections().empty());
  CHECK(processor.point_cloud().empty());
}

TEST_CASE("TDM virtual array angle estimate accounts for channel ordering") {
  radarsim::RadarConfig config;
  config.enable_noise = false;
  config.if_cutoff_hz = config.fs_hz / 2.0;
  const radarsim::Target target{{6.0, 30.0, 0.0}, {}, 1.0};
  radarsim::RadarCube cube(config.num_rx, config.num_tx, config.num_slow,
                           config.num_fast);
  radarsim::FastEngine engine;
  engine.generate(config, std::span(&target, 1), 0.0, cube);

  radarsim::RadarSignalProcessor processor(config, cube, {});
  processor.run();

  REQUIRE_FALSE(processor.detections().empty());
  const auto strongest = std::max_element(processor.detections().begin(),
                                          processor.detections().end(),
                                          [](const auto &lhs, const auto &rhs) {
                                            return lhs.power_w < rhs.power_w;
                                          });
  const auto detection_index =
      static_cast<std::size_t>(strongest - processor.detections().begin());
  const auto &point = processor.point_cloud()[detection_index];
  CHECK(point.x_m == doctest::Approx(target.position_m.x).epsilon(0.20));
  CHECK(point.y_m == doctest::Approx(target.position_m.y).epsilon(0.10));
}

TEST_CASE("fixed point and closed form retarded time agree") {
  const radarsim::Target target{{40.0, 2.0, 0.0}, {-60.0, -3.0, 0.0}, 1.0};
  const double iterative = radarsim::solve_reflection_time_fixed_point(
      target, {0.0, 0.0, 0.0}, 0.02, 0.0, 1e-15, 20);
  const double closed = radarsim::solve_reflection_time_closed_form(
      target, {0.0, 0.0, 0.0}, 0.02, 0.0);
  CHECK(iterative == doctest::Approx(closed).epsilon(1e-12));
}

TEST_CASE("retarded-time solver converges at late frame timestamps") {
  const double frame_start = 188.0 * 0.07;
  const double receive_time = frame_start + 29.0 * 3.0 * 60e-6;
  const radarsim::Target guardrail{
      {260.0 - 30.0 * frame_start, 8.5, 0.0}, {-30.0, 0.0, 0.0}, 0.2};
  const radarsim::Vec3 rx{0.005844, 0.0, 0.0};

  const double reflection_time = radarsim::solve_reflection_time_fixed_point(
      guardrail, rx, receive_time, frame_start, 1e-15, 12);
  const radarsim::Vec3 reflection_position =
      guardrail.position_m +
      guardrail.velocity_m_per_s * (reflection_time - frame_start);
  const double next_iteration =
      receive_time - radarsim::norm(reflection_position - rx) /
                         radarsim::speed_of_light_m_per_s;

  CHECK(std::abs(next_iteration - reflection_time) <= 4e-15);
}

TEST_CASE("static target range peak is within one range bin") {
  auto config = test_config();
  const radarsim::Target target{{18.0, 0.0, 0.0}, {}, 1.0};
  radarsim::RadarCube cube(config.num_rx, config.num_tx, config.num_slow,
                           config.num_fast);
  radarsim::FastEngine engine;
  engine.generate(config, std::span(&target, 1), 0.0, cube);
  const auto result = radarsim::process_range_doppler(config, cube);
  const auto [range_bin, doppler_bin] = peak_of(result);
  CHECK(doppler_bin == result.num_doppler / 2);
  const double range_bin_width =
      radarsim::speed_of_light_m_per_s * config.fs_hz /
      (2.0 * config.slope_hz_per_s() * config.num_fast);
  CHECK(std::abs(result.range_axis_m[range_bin] - 18.0) <= range_bin_width);
}

TEST_CASE(
    "moving target Doppler sign is positive away and negative approaching") {
  auto config = test_config();
  const radarsim::Target target{{15.0, 0.0, 0.0}, {-6.0, 0.0, 0.0}, 1.0};
  radarsim::RadarCube cube(config.num_rx, config.num_tx, config.num_slow,
                           config.num_fast);
  radarsim::FastEngine engine;
  engine.generate(config, std::span(&target, 1), 0.0, cube);
  const auto result = radarsim::process_range_doppler(config, cube);
  const auto [range_bin, doppler_bin] = peak_of(result);
  (void)range_bin;
  CHECK(result.velocity_axis_m_per_s[doppler_bin] < 0.0);
  CHECK(result.velocity_axis_m_per_s[doppler_bin] ==
        doctest::Approx(-6.0).epsilon(0.08));
}

TEST_CASE("targets separate in range and Doppler") {
  auto config = test_config();
  const std::array<radarsim::Target, 2> same_range{
      {{{18.0, 0.0, 0.0}, {-4.0, 0.0, 0.0}, 1.0},
       {{18.0, 0.0, 0.0}, {4.0, 0.0, 0.0}, 1.0}}};
  radarsim::RadarCube cube(config.num_rx, config.num_tx, config.num_slow,
                           config.num_fast);
  radarsim::FastEngine engine;
  engine.generate(config, same_range, 0.0, cube);
  auto result = radarsim::process_range_doppler(config, cube);
  const double range_step = result.range_axis_m[1] - result.range_axis_m[0];
  const std::size_t range_bin =
      static_cast<std::size_t>(std::lround(18.0 / range_step));
  const auto nearest_bin = [&result](double velocity) {
    return static_cast<std::size_t>(
        std::min_element(result.velocity_axis_m_per_s.begin(),
                         result.velocity_axis_m_per_s.end(),
                         [velocity](double left, double right) {
                           return std::abs(left - velocity) <
                                  std::abs(right - velocity);
                         }) -
        result.velocity_axis_m_per_s.begin());
  };
  const auto local_doppler_peak = [&result, range_bin,
                                   &nearest_bin](double velocity) {
    const std::size_t center = nearest_bin(velocity);
    std::size_t best = center;
    for (std::size_t bin = center > 2 ? center - 2 : 0;
         bin < std::min(result.num_doppler, center + 3); ++bin) {
      if (result.power(range_bin, bin) > result.power(range_bin, best)) {
        best = bin;
      }
    }
    return best;
  };
  const std::size_t toward = local_doppler_peak(-4.0);
  const std::size_t away = local_doppler_peak(4.0);
  CHECK(toward != away);
  CHECK(result.velocity_axis_m_per_s[toward] ==
        doctest::Approx(-4.0).epsilon(0.08));
  CHECK(result.velocity_axis_m_per_s[away] ==
        doctest::Approx(4.0).epsilon(0.08));

  const std::array<radarsim::Target, 2> same_velocity{
      {{{12.0, 0.0, 0.0}, {}, 1.0}, {{27.0, 0.0, 0.0}, {}, 1.0}}};
  engine.generate(config, same_velocity, 0.0, cube);
  result = radarsim::process_range_doppler(config, cube);
  const std::size_t center_doppler = result.num_doppler / 2;
  const auto local_range_peak = [&result, center_doppler,
                                 range_step](double range_m) {
    const std::size_t center =
        static_cast<std::size_t>(std::lround(range_m / range_step));
    std::size_t best = center;
    for (std::size_t bin = center > 2 ? center - 2 : 0;
         bin < std::min(result.num_range, center + 3); ++bin) {
      if (result.power(bin, center_doppler) >
          result.power(best, center_doppler)) {
        best = bin;
      }
    }
    return best;
  };
  const std::size_t first_range = local_range_peak(12.0);
  const std::size_t second_range = local_range_peak(27.0);
  CHECK(first_range != second_range);
  CHECK(std::abs(result.range_axis_m[first_range] - 12.0) <= range_step);
  CHECK(std::abs(result.range_axis_m[second_range] - 27.0) <= range_step);
  const double first_peak = result.power(first_range, center_doppler);
  const double second_peak = result.power(second_range, center_doppler);
  CHECK(second_peak > first_peak * 0.01);
}

TEST_CASE(
    "bistatic return power follows inverse fourth power at equal ranges") {
  auto config = test_config();
  config.num_slow = 1;
  radarsim::RadarCube cube(config.num_rx, config.num_tx, 1, config.num_fast);
  radarsim::FastEngine engine;
  const radarsim::Target near_target{{10.0, 0.0, 0.0}, {}, 1.0};
  const radarsim::Target far_target{{20.0, 0.0, 0.0}, {}, 1.0};
  engine.generate(config, std::span(&near_target, 1), 0.0, cube);
  const double near_power = mean_power(cube);
  engine.generate(config, std::span(&far_target, 1), 0.0, cube);
  const double far_power = mean_power(cube);
  const double expected_near_power =
      config.tx_power_w * config.tx_gain_linear * config.rx_gain_linear *
      std::pow(config.wavelength_m(), 2) /
      (std::pow(4.0 * std::numbers::pi, 3) * std::pow(10.0, 4));
  CHECK(near_power == doctest::Approx(expected_near_power).epsilon(1e-5));
  CHECK(near_power / far_power == doctest::Approx(16.0).epsilon(0.015));
}

TEST_CASE("ADC quantization stays within full scale") {
  auto config = test_config();
  config.num_slow = 1;
  config.adc_bits = 2;
  config.adc_full_scale_power_w = 1.0;
  const radarsim::Target target{{10.0, 0.0, 0.0}, {}, 1.0};
  radarsim::RadarCube cube(config.num_rx, config.num_tx, config.num_slow,
                           config.num_fast);
  radarsim::FastEngine engine;
  engine.generate(config, std::span(&target, 1), 0.0, cube);
  const double adc_peak = std::sqrt(config.adc_full_scale_power_w / 2.0);
  for (const auto sample : cube.samples()) {
    CHECK(std::abs(sample.real()) <= adc_peak);
    CHECK(std::abs(sample.imag()) <= adc_peak);
  }
}

TEST_CASE("RX phase progression follows target azimuth") {
  auto config = test_config();
  config.num_rx = 4;
  config.rx_positions_m = {{0.0, 0.0, 0.0},
                           {0.001948, 0.0, 0.0},
                           {0.003896, 0.0, 0.0},
                           {0.005844, 0.0, 0.0}};
  config.num_slow = 1;
  const radarsim::Target target{{3.0, 0.0, 10.0}, {}, 1.0};
  radarsim::RadarCube cube(config.num_rx, config.num_tx, config.num_slow,
                           config.num_fast);
  radarsim::FastEngine engine;
  engine.generate(config, std::span(&target, 1), 0.0, cube);
  const std::size_t fast = 20;
  const double expected =
      -2.0 * std::numbers::pi * 0.001948 *
      (target.position_m.x / radarsim::norm(target.position_m)) /
      config.wavelength_m();
  for (std::size_t rx = 0; rx + 1 < config.num_rx; ++rx) {
    const auto left = cube(rx, 0, 0, fast);
    const auto right = cube(rx + 1, 0, 0, fast);
    const auto ratio = std::complex<double>(right.real(), right.imag()) /
                       std::complex<double>(left.real(), left.imag());
    const double measured = std::arg(ratio);
    CHECK(std::remainder(measured - expected, 2.0 * std::numbers::pi) ==
          doctest::Approx(0.0).epsilon(0.025));
  }
}

TEST_CASE(
    "fast engine matches reference and preserves range-Doppler coupling") {
  auto config = test_config();
  config.num_fast = 512;
  config.num_slow = 64;
  config.chirp_time_s = 60.0e-6;
  config.chirp_repetition_s = 70.0e-6;
  const radarsim::Target target{{20.0, 0.0, 0.0}, {60.0, 0.0, 0.0}, 1.0};
  radarsim::RadarCube exact(config.num_rx, config.num_tx, config.num_slow,
                            config.num_fast);
  radarsim::RadarCube approximate(config.num_rx, config.num_tx, config.num_slow,
                                  config.num_fast);
  radarsim::RetardedPointModel reference;
  radarsim::FastEngine fast;
  reference.generate(config, std::span(&target, 1), 0.0, exact);
  fast.generate(config, std::span(&target, 1), 0.0, approximate);
  double error_power = 0.0;
  double signal_power = 0.0;
  for (std::size_t i = 0; i < exact.size(); ++i) {
    error_power += std::norm(exact.samples()[i] - approximate.samples()[i]);
    signal_power += std::norm(exact.samples()[i]);
  }
  CHECK(std::sqrt(error_power / signal_power) < 0.002);

  const auto moving_result = radarsim::process_range_doppler(config, exact);
  const auto stop_hop = make_stop_hop_cube(config, target);
  const auto stop_result = radarsim::process_range_doppler(config, stop_hop);
  const auto moving_peak = peak_of(moving_result).first;
  const auto stop_peak = peak_of(stop_result).first;
  CHECK(std::abs(static_cast<std::ptrdiff_t>(moving_peak) -
                 static_cast<std::ptrdiff_t>(stop_peak)) >= 1);
}

TEST_CASE("range and velocity aliases fold onto their predicted bins") {
  auto config = test_config();
  const double unambiguous_range = config.max_range_m();
  const radarsim::Target far_target{
      {1.2 * unambiguous_range, 0.0, 0.0}, {}, 1.0};
  radarsim::RadarCube cube(config.num_rx, config.num_tx, config.num_slow,
                           config.num_fast);
  radarsim::FastEngine engine;
  engine.generate(config, std::span(&far_target, 1), 0.0, cube);
  auto result = radarsim::process_range_doppler(config, cube);
  const auto [range_bin, unused_doppler] = peak_of(result);
  (void)unused_doppler;
  CHECK(result.range_axis_m[range_bin] ==
        doctest::Approx(0.8 * unambiguous_range).epsilon(0.06));

  const double max_velocity = config.max_unambiguous_velocity_m_per_s();
  const radarsim::Target fast_target{
      {10.0, 0.0, 0.0}, {1.25 * max_velocity, 0.0, 0.0}, 1.0};
  engine.generate(config, std::span(&fast_target, 1), 0.0, cube);
  result = radarsim::process_range_doppler(config, cube);
  const auto [unused_range, velocity_bin] = peak_of(result);
  (void)unused_range;
  CHECK(result.velocity_axis_m_per_s[velocity_bin] < 0.0);
  CHECK(result.velocity_axis_m_per_s[velocity_bin] ==
        doctest::Approx(-0.75 * max_velocity).epsilon(0.15));
}

TEST_CASE("thermal noise power matches kTB times noise figure") {
  auto config = test_config();
  config.num_slow = 128;
  config.enable_noise = true;
  config.if_cutoff_hz = config.fs_hz / 2.0;
  config.rng_seed = 1234567;
  radarsim::RadarCube cube(config.num_rx, config.num_tx, config.num_slow,
                           config.num_fast);
  radarsim::FastEngine engine;
  engine.generate(config, {}, 0.0, cube);
  CHECK(mean_power(cube) ==
        doctest::Approx(config.noise_power_w()).epsilon(0.025));
}

TEST_CASE("seeded receiver noise is repeatable and changes by frame") {
  auto config = test_config();
  config.enable_noise = true;
  config.rng_seed = 42;
  radarsim::RadarCube first(config.num_rx, config.num_tx, config.num_slow,
                            config.num_fast);
  radarsim::RadarCube second(config.num_rx, config.num_tx, config.num_slow,
                             config.num_fast);
  radarsim::RadarCube next_frame(config.num_rx, config.num_tx, config.num_slow,
                                 config.num_fast);
  radarsim::FastEngine engine;
  engine.generate(config, {}, 0.0, first);
  engine.generate(config, {}, 0.0, second);
  engine.generate(config, {}, 0.07, next_frame);
  CHECK(std::equal(first.samples().begin(), first.samples().end(),
                   second.samples().begin()));
  CHECK_FALSE(std::equal(first.samples().begin(), first.samples().end(),
                         next_frame.samples().begin()));
}