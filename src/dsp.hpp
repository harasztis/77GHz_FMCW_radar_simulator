#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "radarsim.hpp"

namespace radarsim {

struct CfarConfig {
  std::size_t guard_range = 2;
  std::size_t guard_doppler = 2;
  std::size_t train_range = 8;
  std::size_t train_doppler = 4;
  double rank_low_fraction = 0.50;
  double rank_high_fraction = 0.85;
  double threshold_factor = 12.0;
  double doppler_sidelobe_rejection_db = 0.0;
};

struct AngleConfig {
  std::size_t azimuth_fft_size = 64;
  std::size_t elevation_fft_size = 16;
  std::size_t elevation_rows = 1;
  double azimuth_spacing_wavelengths = 0.5;
  double elevation_spacing_wavelengths = 0.5;
};

struct RcsConfig {
  double calibration_db = 0.0;
};

struct BackendConfig {
  CfarConfig cfar;
  AngleConfig angle;
  RcsConfig rcs;
};

struct Detection {
  std::size_t range_bin = 0;
  std::size_t doppler_bin = 0;
  double power_w = 0.0;
  double snr_db = 0.0;
  double range_m = 0.0;
  double velocity_m_per_s = 0.0;
  double azimuth_rad = 0.0;
  double elevation_rad = 0.0;
  double rcs_dbsm = 0.0;
};

struct PointCloudPoint {
  double x_m = 0.0;
  double y_m = 0.0;
  double z_m = 0.0;
  double velocity_m_per_s = 0.0;
  double rcs_dbsm = 0.0;
  double snr_db = 0.0;
};

using PointCloud = std::vector<PointCloudPoint>;

class RadarSignalProcessor {
public:
  RadarSignalProcessor(const RadarConfig &config, const RadarCube &cube,
                       DspConfig dsp, const BackendConfig &backend = {});

  void run();
  void run_frontend();
  void run_backend();

  const RangeDopplerResult &nci_spectrum() const { return nci_; }
  const std::vector<Detection> &detections() const { return detections_; }
  const PointCloud &point_cloud() const { return point_cloud_; }

private:
  using ComplexVector = std::vector<std::complex<double>>;

  struct SpatialPeak {
    double azimuth_frequency = 0.0;
    double elevation_frequency = 0.0;
  };

  void radar_frontend();
  void radar_backend();

  void load_time_signal();
  void do_range_fft();
  void do_doppler_fft();
  void create_nci_spectrum();
  void gos_cfar();
  void local_max_detection();

  void dv_converter();
  void angle_estimation();
  void elevation_estimation();
  void azimuth_estimation();
  void rcs_estimation();
  void point_cloud_creation();

  void validate_inputs() const;
  void resolve_dimensions();
  void resolve_array_geometry();
  void build_windows();
  void build_axes();

  void copy_chirp_to_time_signal(std::size_t channel, std::size_t slow);
  void fold_range_spectrum();
  std::complex<double> folded_range_sample(std::size_t channel,
                                           std::size_t slow,
                                           std::size_t range) const;
  bool has_mirror_bin(std::size_t range) const;

  void accumulate_channel_power(std::size_t channel);
  void convert_power_to_db();

  void evaluate_cfar_row(std::size_t range);
  void collect_training_cells(std::size_t range, std::size_t doppler,
                              std::vector<double> &training_cells) const;
  double estimate_noise_gos(std::vector<double> &training_cells) const;

  bool is_local_maximum(std::size_t range, std::size_t doppler) const;
  Detection make_detection(std::size_t range, std::size_t doppler) const;

  SpatialPeak find_spatial_peak(const Detection &detection) const;
  ComplexVector gather_virtual_array(const Detection &detection) const;

  std::size_t cell_index(std::size_t range, std::size_t doppler) const;
  std::size_t wrap_doppler(std::ptrdiff_t doppler) const;
  std::size_t unshifted_doppler_bin(std::size_t shifted_bin) const;

  const RadarConfig &config_;
  const RadarCube &cube_;
  DspConfig dsp_;
  BackendConfig backend_;

  std::size_t fft_fast_ = 0;
  std::size_t fft_slow_ = 0;
  std::size_t num_range_ = 0;
  std::size_t channel_count_ = 0;
  std::size_t azimuth_columns_ = 0;
  std::size_t elevation_fft_size_ = 1;
  std::vector<std::size_t> virtual_array_channels_;
  std::size_t fast_transform_count_ = 0;
  std::size_t slow_transform_count_ = 0;

  std::vector<double> fast_window_;
  std::vector<double> slow_window_;
  double power_scale_ = 1.0;

  ComplexVector time_signal_;
  ComplexVector range_fft_;
  ComplexVector doppler_fft_;

  RangeDopplerResult nci_;
  std::vector<double> cfar_noise_w_;
  std::vector<std::uint8_t> cfar_exceeded_;

  std::vector<Detection> detections_;
  std::vector<SpatialPeak> spatial_peaks_;
  PointCloud point_cloud_;
};

PointCloud process_point_cloud(const RadarConfig &config,
                               const RadarCube &cube,
                               DspConfig dsp = {},
                               const BackendConfig &backend = {});

} // namespace radarsim