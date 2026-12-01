#pragma once

#include "dsp.hpp"
#include "radarsim.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace radarsim::demo {

class ScenarioError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

struct PointSpec {
  std::string name;
  std::string kind;
  Vec3 initial_position_global_m{};
  std::optional<Vec3> final_position_global_m;
  Vec3 velocity_global_m_per_s{};
  Vec3 oscillation_amplitude_global_m{};
  double oscillation_period_s{};
  double oscillation_phase_rad{};
  double rcs_m2{};
  std::size_t first_active_cycle{};
  std::size_t last_active_cycle{};
};

struct Scenario {
  std::size_t cycles{};
  double frame_period_s{};
  double field_of_view_deg{120.0};
  Vec3 ego_initial_position_global_m{};
  Vec3 ego_velocity_global_m_per_s{};
  double rcs_jitter_sigma_db{};
  double rcs_jitter_limit_db{};
  std::uint64_t seed{};
  std::vector<PointSpec> points;
};

struct ScenarioPoint {
  std::string name;
  std::string kind;
  Target target;
  bool active{};
};

struct RadarDetection {
  double range_m{};
  double radial_velocity_m_per_s{};
  double power_w{};
  double x_m{};
  double y_m{};
  double z_m{};
  double rcs_dbsm{};
  double snr_db{};
};

struct ScenarioFrame {
  double start_time_s{};
  std::vector<Target> targets;
  std::vector<ScenarioPoint> points;
  std::vector<RadarDetection> radar_detections;
  std::optional<RangeDopplerResult> nci_spectrum;
};

Scenario parse_scenario_json(std::string_view json);
Scenario load_scenario_json(const std::filesystem::path &path);
std::vector<ScenarioFrame> generate_scenario_frames(const Scenario &scenario);
[[nodiscard]] bool is_within_field_of_view(const Vec3 &position,
                                           double field_of_view_deg) noexcept;
std::vector<RadarDetection>
extract_radar_detections(const RangeDopplerResult &range_doppler,
                         std::size_t max_detections = 64);
std::vector<RadarDetection>
extract_radar_detections(const PointCloud &point_cloud,
                         std::size_t max_detections = 64,
                         double field_of_view_deg = 180.0);
bool write_point_cloud_svg(const std::filesystem::path &path,
                           const Scenario &scenario,
                           const std::vector<ScenarioFrame> &frames,
                           const RadarConfig &radar_config, std::string &error);

} // namespace radarsim::demo
