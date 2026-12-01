#include "scenario.hpp"

#include <doctest/doctest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>

namespace {

constexpr std::string_view moving_scenario = R"({
  "cycles": 2,
  "frame_period_ms": 1000,
  "ego": {
    "initial_position_global_m": [0, 0],
    "velocity_global_m_per_s": [0, 0]
  },
  "rcs_jitter_sigma_db": 0,
  "rcs_jitter_limit_db": 0,
  "seed": 1,
  "targets": [{
    "name": "approaching",
    "type": "car",
    "initial_position_global_m": [10, -1],
    "final_position_global_m": [8, -1],
    "velocity_global_m_per_s": [-2, 0],
    "rcs_m2": 4
  }],
  "guardrails": [{
    "name": "rail",
    "x_start_global_m": 1,
    "x_end_global_m": 3,
    "y_global_m": 5,
    "spacing_m": 1,
    "rcs_m2": 0.2
  }]
})";

} // namespace

TEST_CASE("scenario generation moves arbitrary points and expands guardrails") {
  const auto scenario = radarsim::demo::parse_scenario_json(moving_scenario);
  const auto frames = radarsim::demo::generate_scenario_frames(scenario);

  REQUIRE(frames.size() == 2);
  REQUIRE(frames[0].points.size() == 4);
  REQUIRE(frames[1].points.size() == 4);
  CHECK(frames[0].targets.size() == 4);
  CHECK(frames[1].targets.size() == 4);
  CHECK(frames[0].start_time_s == doctest::Approx(0.0));
  CHECK(frames[1].start_time_s == doctest::Approx(1.0));
  CHECK(frames[0].points[0].target.position_m.x == doctest::Approx(10.0));
  CHECK(frames[0].points[0].target.position_m.y == doctest::Approx(-1.0));
  CHECK(frames[1].points[0].target.position_m.x == doctest::Approx(8.0));
  CHECK(frames[1].points[0].target.position_m.y == doctest::Approx(-1.0));
  CHECK(frames[1].points[0].target.velocity_m_per_s.x == doctest::Approx(-2.0));
  CHECK(frames[1].points[0].target.rcs_m2 == doctest::Approx(4.0));
  CHECK(frames[0].points[1].kind == "guardrail");
  CHECK(frames[0].points[3].target.position_m.x == doctest::Approx(3.0));
}

TEST_CASE("scenario RCS noise is seeded and bounded") {
  constexpr std::string_view noisy_scenario = R"({
    "cycles": 8,
    "frame_period_ms": 70,
    "ego": {
      "initial_position_global_m": [0, 0],
      "velocity_global_m_per_s": [0, 0]
    },
    "rcs_jitter_sigma_db": 0.4,
    "rcs_jitter_limit_db": 0.8,
    "seed": 42,
    "targets": [{
      "name": "static",
      "type": "car",
      "initial_position_global_m": [10, 0],
      "final_position_global_m": [10, 0],
      "velocity_global_m_per_s": [0, 0],
      "rcs_m2": 10
    }]
  })";
  const auto scenario = radarsim::demo::parse_scenario_json(noisy_scenario);
  const auto first_run = radarsim::demo::generate_scenario_frames(scenario);
  const auto second_run = radarsim::demo::generate_scenario_frames(scenario);
  bool observed_variation = false;
  for (std::size_t cycle = 0; cycle < first_run.size(); ++cycle) {
    const double rcs = first_run[cycle].points[0].target.rcs_m2;
    CHECK(rcs >= 10.0 * std::pow(10.0, -0.08));
    CHECK(rcs <= 10.0 * std::pow(10.0, 0.08));
    CHECK(rcs == doctest::Approx(second_run[cycle].points[0].target.rcs_m2));
    observed_variation |=
        cycle > 0 && rcs != first_run[0].points[0].target.rcs_m2;
  }
  CHECK(observed_variation);
}

TEST_CASE("scenario rejects inconsistent target endpoint and malformed JSON") {
  constexpr std::string_view inconsistent = R"({
    "cycles": 2,
    "frame_period_ms": 70,
    "ego": {
      "initial_position_global_m": [0, 0],
      "velocity_global_m_per_s": [0, 0]
    },
    "rcs_jitter_sigma_db": 0,
    "rcs_jitter_limit_db": 0,
    "seed": 1,
    "targets": [{
      "name": "invalid",
      "type": "car",
      "initial_position_global_m": [10, 0],
      "final_position_global_m": [9, 0],
      "velocity_global_m_per_s": [-2, 0],
      "rcs_m2": 1
    }]
  })";
  CHECK_THROWS_AS(radarsim::demo::parse_scenario_json(inconsistent),
                  radarsim::demo::ScenarioError);
  CHECK_THROWS_AS(radarsim::demo::parse_scenario_json(R"({"cycles": 1,})"),
                  radarsim::demo::ScenarioError);
}

TEST_CASE(
    "global target and static guardrail positions convert to ego-relative") {
  constexpr std::string_view global_scenario = R"({
    "cycles": 3,
    "frame_period_ms": 1000,
    "ego": {
      "initial_position_global_m": [100, 5],
      "velocity_global_m_per_s": [10, 0]
    },
    "rcs_jitter_sigma_db": 0,
    "rcs_jitter_limit_db": 0,
    "seed": 1,
    "targets": [{
      "name": "late_target",
      "type": "car",
      "initial_position_global_m": [150, 8],
      "final_position_global_m": [166, 8],
      "velocity_global_m_per_s": [8, 0],
      "active_cycles": [1, 2],
      "rcs_m2": 1
    }],
    "guardrails": [{
      "name": "static_rail",
      "x_start_global_m": 150,
      "x_end_global_m": 150,
      "y_global_m": 10,
      "spacing_m": 5,
      "rcs_m2": 0.2
    }]
  })";
  const auto scenario = radarsim::demo::parse_scenario_json(global_scenario);
  const auto frames = radarsim::demo::generate_scenario_frames(scenario);

  REQUIRE(frames.size() == 3);
  CHECK(frames[0].points.size() == 2);
  CHECK_FALSE(frames[0].points[0].active);
  CHECK(frames[1].points[0].active);
  CHECK(frames[0].targets.size() == 1);
  CHECK(frames[1].targets.size() == 2);
  CHECK(frames[0].targets[0].position_m.x == doctest::Approx(50.0));
  CHECK(frames[1].points[0].target.position_m.x == doctest::Approx(48.0));
  CHECK(frames[1].points[0].target.velocity_m_per_s.x == doctest::Approx(-2.0));
  CHECK(frames[0].points[1].target.position_m.x == doctest::Approx(50.0));
  CHECK(frames[1].points[1].target.position_m.x == doctest::Approx(40.0));
  CHECK(frames[2].points[1].target.position_m.x == doctest::Approx(30.0));
  CHECK(frames[2].points[1].target.velocity_m_per_s.x ==
        doctest::Approx(-10.0));
  CHECK(frames[1].targets[0].position_m.x == doctest::Approx(48.0));
}

TEST_CASE("sinusoidal global motion has constant ego-relative amplitude") {
  constexpr std::string_view sine_scenario = R"({
    "cycles": 5,
    "frame_period_ms": 500,
    "ego": {
      "initial_position_global_m": [0, 0],
      "velocity_global_m_per_s": [5, 0]
    },
    "rcs_jitter_sigma_db": 0,
    "rcs_jitter_limit_db": 0,
    "seed": 1,
    "targets": [{
      "name": "lead",
      "type": "car",
      "initial_position_global_m": [20, 0],
      "final_position_global_m": [30, 0],
      "velocity_global_m_per_s": [5, 0],
      "sinusoidal_motion": {
        "amplitude_global_m": [2, 0],
        "period_s": 2,
        "phase_rad": 0
      },
      "rcs_m2": 1
    }]
  })";
  const auto scenario = radarsim::demo::parse_scenario_json(sine_scenario);
  const auto frames = radarsim::demo::generate_scenario_frames(scenario);

  REQUIRE(frames.size() == 5);
  CHECK(frames[0].points[0].target.position_m.x == doctest::Approx(20.0));
  CHECK(frames[1].points[0].target.position_m.x == doctest::Approx(22.0));
  CHECK(frames[2].points[0].target.position_m.x == doctest::Approx(20.0));
  CHECK(frames[3].points[0].target.position_m.x == doctest::Approx(18.0));
  CHECK(frames[4].points[0].target.position_m.x == doctest::Approx(20.0));
}

TEST_CASE("field of view uses the forward axis and configured angle") {
  CHECK(radarsim::demo::is_within_field_of_view({10.0, 0.0, 0.0}, 120.0));
  CHECK(radarsim::demo::is_within_field_of_view({10.0, 10.0, 0.0}, 120.0));
  CHECK_FALSE(
      radarsim::demo::is_within_field_of_view({10.0, 20.0, 0.0}, 120.0));
  CHECK_FALSE(
      radarsim::demo::is_within_field_of_view({-10.0, 0.0, 0.0}, 120.0));
}

TEST_CASE("range-Doppler detection extraction suppresses the noise floor") {
  radarsim::RangeDopplerResult result;
  result.num_range = 5;
  result.num_doppler = 8;
  result.range_axis_m = {0.0, 10.0, 20.0, 30.0, 40.0};
  result.velocity_axis_m_per_s = {-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0};
  result.power_w.assign(result.num_range * result.num_doppler, 1.0);
  result.power_w[2 * result.num_doppler + 3] = 100.0;
  result.power_w[2 * result.num_doppler + 4] = 50.0;

  const auto detections = radarsim::demo::extract_radar_detections(result);

  REQUIRE(detections.size() == 1);
  CHECK(detections[0].range_m == doctest::Approx(20.0));
  CHECK(detections[0].radial_velocity_m_per_s == doctest::Approx(-1.0));
  CHECK(detections[0].power_w == doctest::Approx(100.0));
}

TEST_CASE(
    "point-cloud detections use the top-down plot coordinate convention") {
  const radarsim::PointCloud point_cloud{{3.0, 10.0, 2.0, -1.0, 5.0, 7.0}};

  const auto detections = radarsim::demo::extract_radar_detections(point_cloud);

  REQUIRE(detections.size() == 1);
  CHECK(detections[0].x_m == doctest::Approx(10.0));
  CHECK(detections[0].y_m == doctest::Approx(3.0));
  CHECK(detections[0].z_m == doctest::Approx(2.0));
}

TEST_CASE("point-cloud output filters detections outside the scenario FOV") {
  const radarsim::PointCloud point_cloud{{9.0, 0.0, 0.0, 0.0, 0.0, 20.0},
                                         {3.0, 10.0, 0.0, 0.0, 0.0, 10.0}};

  const auto detections =
      radarsim::demo::extract_radar_detections(point_cloud, 64, 120.0);

  REQUIRE(detections.size() == 1);
  CHECK(detections[0].x_m == doctest::Approx(10.0));
  CHECK(detections[0].y_m == doctest::Approx(3.0));
}

TEST_CASE("point-cloud output is a standalone SVG document") {
  constexpr std::string_view shape_scenario = R"({
    "cycles": 2,
    "frame_period_ms": 1000,
    "ego": {
      "initial_position_global_m": [0, 0],
      "velocity_global_m_per_s": [0, 0]
    },
    "rcs_jitter_sigma_db": 0,
    "rcs_jitter_limit_db": 0,
    "seed": 1,
    "targets": [
      {
        "name": "car",
        "type": "car",
        "initial_position_global_m": [10, -1],
        "final_position_global_m": [10, -1],
        "velocity_global_m_per_s": [0, 0],
        "rcs_m2": 4
      },
      {
        "name": "truck",
        "type": "truck",
        "initial_position_global_m": [15, 1],
        "final_position_global_m": [15, 1],
        "velocity_global_m_per_s": [0, 0],
        "rcs_m2": 10
      },
      {
        "name": "pedestrian",
        "type": "pedestrian",
        "initial_position_global_m": [8, 2],
        "final_position_global_m": [8, 2],
        "velocity_global_m_per_s": [0, 0],
        "rcs_m2": 0.5
      }
    ],
    "guardrails": [{
      "name": "rail",
      "x_start_global_m": 1,
      "x_end_global_m": 3,
      "y_global_m": 5,
      "spacing_m": 1,
      "rcs_m2": 0.2
    }]
  })";
  const auto scenario = radarsim::demo::parse_scenario_json(shape_scenario);
  auto frames = radarsim::demo::generate_scenario_frames(scenario);
  radarsim::RangeDopplerResult nci_spectrum;
  nci_spectrum.num_range = 2;
  nci_spectrum.num_doppler = 4;
  nci_spectrum.range_axis_m = {0.0, 5.0};
  nci_spectrum.velocity_axis_m_per_s = {-4.0, -2.0, 2.0, 4.0};
  nci_spectrum.power_w.assign(8, 1.0e-9);
  nci_spectrum.power_db = {-120.0, -110.0, -100.0, -90.0,
                           -80.0,  -70.0,  -60.0,  -50.0};
  for (auto &frame : frames) {
    frame.nci_spectrum = nci_spectrum;
  }
  frames[0].radar_detections.push_back({10.0, -1.0, 2.0, 5.0, 2.0, 0.0});
  const auto path =
      std::filesystem::temp_directory_path() / "radarsim_scenario_test.svg";
  std::string error;
  const radarsim::RadarConfig radar_config;
  REQUIRE(radarsim::demo::write_point_cloud_svg(path, scenario, frames,
                                                radar_config, error));

  std::ifstream input(path, std::ios::binary);
  REQUIRE(input.good());
  const std::string document{std::istreambuf_iterator<char>(input),
                             std::istreambuf_iterator<char>()};
  CHECK(document.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"));
  CHECK(document.find("<svg xmlns=\"http://www.w3.org/2000/svg\"") !=
        std::string::npos);
  CHECK(document.find("<!doctype html>") == std::string::npos);
  CHECK(document.find("id=\"slider-control\"") != std::string::npos);
  CHECK(document.find("id=\"play-button\"") != std::string::npos);
  CHECK(document.find("Ground truth + radar point cloud (ego-relative X-Y)") !=
        std::string::npos);
  CHECK(document.find("id=\"top-down-clip\"") != std::string::npos);
  CHECK(document.find("id=\"nci-clip\"") != std::string::npos);
  CHECK(document.find("range-doppler-clip") == std::string::npos);
  CHECK(document.find("NCI Range-Doppler spectrum") != std::string::npos);
  CHECK(document.find("Range (m)</text>") != std::string::npos);
  CHECK(document.find("<rect class=\"nci-cell\"") != std::string::npos);
  CHECK(document.find("const nciFrameData = [") != std::string::npos);
  CHECK(document.find("function updateNciHeatmap()") != std::string::npos);
  CHECK(document.find("class=\"ego-vehicle\"") != std::string::npos);
  CHECK(document.find("front bumper at (0, 0)") != std::string::npos);
  CHECK(document.find("<line class=\"axis\"") == std::string::npos);
  const auto first_zero_label = document.find(">0.000</text>");
  REQUIRE(first_zero_label != std::string::npos);
  CHECK(document.find(">0.000</text>", first_zero_label + 1) !=
        std::string::npos);
  CHECK(document.find("<rect class=\"point vehicle-point\" fill=\"#5bc0eb\"") !=
        std::string::npos);
  CHECK(document.find("<rect class=\"point vehicle-point\" fill=\"#f0a202\"") !=
        std::string::npos);
  CHECK(document.find("<circle class=\"point\" fill=\"#9bc53d\"") !=
        std::string::npos);
  CHECK(document.find("<circle class=\"point\" fill=\"#a0a8b0\"") !=
        std::string::npos);
  CHECK(document.find("r=\"6\"") != std::string::npos);
  CHECK(document.find("<circle class=\"radar-detection\"") !=
        std::string::npos);
  CHECK(document.find("cx=\"") != std::string::npos);
  CHECK(document.find("calcMode=\"discrete\"") != std::string::npos);
  CHECK(document.find("requestAnimationFrame") != std::string::npos);
  CHECK(document.ends_with("</svg>\n"));

  input.close();
  std::error_code cleanup_error;
  std::filesystem::remove(path, cleanup_error);
  CHECK_FALSE(cleanup_error);
}
