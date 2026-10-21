import numpy as np
import pytest

from mirrorsuite.simulation import RayMappingParameters, ellipse_height_model, ellipse_slope_model, exact_conic_sag_slope, fit_ellipse_profile, fresnel_kirchhoff, hybrid, load_combined_config, load_simulation_config, ray_mapping, ray_tracing, save_combined_config, save_simulation_config, save_simulation_result, simulate, stationary_phase
from mirrorsuite.surface import Profile, gaussian_smooth_profile, height_to_slope_profile, load_datasets, slope_to_height_profile


def parameters(**changes) -> RayMappingParameters:
    values = dict(p_m=30.0, q_m=0.5, theta_mrad=3.0, ray_count=50000, detector_bins=301)
    values.update(changes)
    return RayMappingParameters(**values)


def test_zero_height_error_matches_ideal() -> None:
    profile = Profile(np.linspace(-50, 50, 501), np.zeros(501), coordinate_unit="mm", value_unit="nm")
    result = ray_mapping(profile, parameters(source_size_kind="gaussian", source_sigma_um=5, divergence_kind="gaussian", divergence_width_urad=2))
    np.testing.assert_allclose(result.ideal, result.with_error)
    assert np.isclose(result.peak_intensity_ratio, 1.0)


def test_ray_tracing_remains_separate_method() -> None:
    profile = Profile(np.linspace(-50, 50, 501), np.zeros(501), coordinate_unit="mm", value_unit="nm")
    result = ray_tracing(profile, parameters(source_size_kind="gaussian", source_sigma_um=5, divergence_width_urad=2))
    assert result.method == "Ray tracing"
    np.testing.assert_allclose(result.ideal, result.with_error)
    assert np.max(result.ideal) == 1.0
    assert np.max(result.with_error) == 1.0
    assert np.isclose(result.peak_intensity_ratio, 1.0)


def test_ray_tracing_resolves_narrow_ideal_focus_with_wide_error() -> None:
    x = np.linspace(-50, 50, 1001)
    profile = Profile(x, 100 * np.sin(2 * np.pi * x / 10), coordinate_unit="mm", value_unit="nm")
    result = ray_tracing(profile, parameters(source_size_kind="gaussian", source_sigma_um=10, divergence_width_urad=0))
    expected = 10 * 0.5 / 30
    assert len(result.coordinates_um) > 301
    assert np.isclose(result.ideal_gaussian_sigma_um, expected, rtol=0.15)


def test_height_and_equivalent_slope_match() -> None:
    x = np.linspace(-50, 50, 1001)
    height_nm = 10 * np.sin(2 * np.pi * x / 20)
    slope_rad = np.gradient(height_nm * 1e-9, x * 1e-3, edge_order=2)
    height = Profile(x, height_nm, coordinate_unit="mm", value_unit="nm")
    slope = Profile(x, slope_rad * 1e6, coordinate_unit="mm", value_unit="urad")
    height_result = ray_mapping(height, parameters(input_kind="height"))
    slope_result = ray_mapping(slope, parameters(input_kind="slope"))
    np.testing.assert_allclose(height_result.coordinates_um, slope_result.coordinates_um)
    np.testing.assert_allclose(height_result.with_error, slope_result.with_error)


def test_error_broadens_point_source_focus() -> None:
    x = np.linspace(-50, 50, 1001)
    profile = Profile(x, 20 * np.sin(2 * np.pi * x / 10), coordinate_unit="mm", value_unit="nm")
    result = ray_mapping(profile, parameters(divergence_kind="uniform", divergence_width_urad=5))
    assert result.error_fwhm_um > result.ideal_fwhm_um
    assert np.all(result.ideal >= 0)
    assert np.all(result.with_error >= 0)


def test_ideal_focus_is_source_demagnification_not_divergence() -> None:
    profile = Profile(np.linspace(-100, 100, 1001), np.zeros(1001), coordinate_unit="mm", value_unit="nm")
    narrow = ray_mapping(profile, parameters(source_size_kind="gaussian", source_sigma_um=10, divergence_kind="uniform", divergence_width_urad=1))
    wide = ray_mapping(profile, parameters(source_size_kind="gaussian", source_sigma_um=10, divergence_kind="uniform", divergence_width_urad=5))
    assert np.isclose(narrow.ideal_fwhm_um, wide.ideal_fwhm_um, rtol=0.12)
    expected_fwhm = 2.35482 * 10 * 0.5 / 30
    assert np.isclose(narrow.ideal_fwhm_um, expected_fwhm, rtol=0.2)


def test_ray_mapping_ideal_is_gaussian() -> None:
    profile = Profile(np.linspace(-100, 100, 1001), np.zeros(1001), coordinate_unit="mm", value_unit="nm")
    result = ray_mapping(profile, parameters(source_size_kind="gaussian", source_sigma_um=12, divergence_width_urad=5))
    assert result.method == "Ray mapping"
    assert result.ideal_fwhm_um > 0
    expected_sigma = 12 * 0.5 / 30
    assert np.isclose(result.ideal_rms_um, expected_sigma, rtol=0.02)
    assert np.isclose(result.ideal_gaussian_sigma_um, expected_sigma, rtol=0.02)
    assert np.isclose(result.ideal_gaussian_fwhm_um, 2.35482 * expected_sigma, rtol=0.02)
    assert np.isclose(result.ideal_rms_um, expected_sigma, rtol=1e-12)
    assert np.isclose(result.ideal_fwhm_um, 2.35482 * expected_sigma, rtol=1e-5)


def test_user_configuration_ideal_sigma_is_exact() -> None:
    x = np.linspace(-44.51, 45.21, 1500)
    profile = Profile(x, np.sin(x) * 1e-5, coordinate_unit="mm", value_unit="mm")
    result = ray_mapping(profile, RayMappingParameters(p_m=71.7, q_m=0.58, theta_mrad=2.86, source_size_kind="gaussian", source_sigma_um=10, divergence_width_urad=0, ray_count=100000))
    expected = 10 * 0.58 / 71.7
    assert np.isclose(result.ideal_rms_um, expected, rtol=1e-14)
    assert np.isclose(result.ideal_gaussian_sigma_um, expected, rtol=1e-14)


def test_exact_ellipse_has_zero_central_sag_and_slope() -> None:
    sag, slope = exact_conic_sag_slope(np.array([0.0]), 30.0, 0.5, 0.003)
    assert sag[0] == 0.0
    assert abs(slope[0]) < 1e-15


def test_ellipse_fit_height_with_fixed_geometry() -> None:
    x_mm = np.linspace(-40, 40, 801)
    x_m = x_mm * 1e-3
    error_m = 3e-9 + 8e-6 * x_m
    values_m = ellipse_height_model(x_m, 0.0, 0.0, 0.0, 30.0, 0.5, 0.003) + error_m
    profile = Profile(x_mm, values_m * 1e9, "height", "mm", "nm", "height")
    result = fit_ellipse_profile(profile, 30.0, 0.5, 3.0, True, True, True, -35, 35)
    assert result.success
    assert result.p_m == 30.0
    assert result.q_m == 0.5
    assert result.theta_mrad == 3.0
    assert result.residual_rms < 1e-3
    assert result.evaluations > 0
    assert np.isclose(result.tilt_rad, -8e-6, rtol=0.02)
    assert result.residual_profile.kind == "height"
    assert result.sample_count == 701


def test_ellipse_fit_slope_with_fixed_geometry() -> None:
    x_mm = np.linspace(-40, 40, 801)
    x_m = x_mm * 1e-3
    error_rad = np.full(x_m.size, 4e-6)
    values_rad = ellipse_slope_model(x_m, 0.0, 0.0, 30.0, 0.5, 0.003) + error_rad
    profile = Profile(x_mm, values_rad * 1e6, "slope", "mm", "µrad", "slope")
    result = fit_ellipse_profile(profile, 30.0, 0.5, 3.0, True, True, True, -30, 30)
    assert result.success
    assert result.residual_rms < 1e-4
    assert result.evaluations > 0
    assert np.isclose(result.offset_si, 4e-6, rtol=0.01)
    assert result.residual_profile.kind == "slope"
    assert result.residual_profile.value_unit == "µrad"


def test_ellipse_fit_recovers_free_theta() -> None:
    x_mm = np.linspace(-30, 30, 601)
    x_m = x_mm * 1e-3
    values = ellipse_slope_model(x_m, 0.0, 2e-6, 30.0, 0.5, 0.0032) * 1e6
    profile = Profile(x_mm, values, "slope", "mm", "µrad", "slope")
    result = fit_ellipse_profile(profile, 30.0, 0.5, 3.0, True, True, False, -25, 25)
    assert np.isclose(result.theta_mrad, 3.2, rtol=2e-2)
    assert result.residual_rms < 0.05


def test_ellipse_fit_uses_ltp_bounds() -> None:
    x_mm = np.linspace(-20, 20, 401)
    values = ellipse_slope_model(x_mm * 1e-3, 0.0, 0.0, 30.0, 0.5, 0.003) * 1e6
    profile = Profile(x_mm, values, "slope", "mm", "µrad", "slope")
    with pytest.raises(ValueError):
        fit_ellipse_profile(profile, 101.0, 0.5, 3.0, False, True, True, -20, 20)


def test_ellipse_fit_rejects_untyped_and_invalid_range() -> None:
    profile = Profile(np.arange(10.0), np.zeros(10), coordinate_unit="mm", value_unit="nm")
    with pytest.raises(ValueError, match="tagged"):
        fit_ellipse_profile(profile, 30, 0.5, 3, True, True, True, 0, 9)
    profile.kind = "height"
    with pytest.raises(ValueError, match="start"):
        fit_ellipse_profile(profile, 30, 0.5, 3, True, True, True, 9, 0)


def test_exact_parabola_matches_central_curvature() -> None:
    y = np.array([-1e-3, 0.0, 1e-3])
    sag, slope = exact_conic_sag_slope(y, np.inf, 0.5, 0.003)
    expected = np.sin(0.003) * y**2 / (4 * 0.5)
    np.testing.assert_allclose(sag, expected, rtol=0.003, atol=1e-15)
    assert slope[0] < 0 < slope[-1]


def test_parabola_traces_parallel_rays_to_focus() -> None:
    profile = Profile(np.linspace(0, 100, 1001), np.zeros(1001), coordinate_unit="mm", value_unit="nm")
    result = ray_tracing(profile, parameters(p_m=np.inf, source_size_kind="point", divergence_width_urad=0))
    assert result.ideal_rms_um < 1e-5
    np.testing.assert_allclose(result.ideal, result.with_error)


def test_simulation_is_deterministic() -> None:
    profile = Profile(np.linspace(-1, 1, 101), np.linspace(-1, 1, 101), coordinate_unit="mm", value_unit="urad")
    first = ray_mapping(profile, parameters(input_kind="slope", divergence_kind="gaussian", divergence_width_urad=3))
    second = ray_mapping(profile, parameters(input_kind="slope", divergence_kind="gaussian", divergence_width_urad=3))
    np.testing.assert_array_equal(first.with_error, second.with_error)


def test_stationary_phase_zero_error_matches_ideal() -> None:
    profile = Profile(np.arange(3.0), np.zeros(3), coordinate_unit="mm", value_unit="nm")
    result = simulate(profile, "Stationary phase", parameters(pupil_samples=256, detector_bins=101))
    assert result.method == "Stationary phase"
    np.testing.assert_allclose(result.ideal, result.with_error)
    assert np.isclose(result.peak_intensity_ratio, 1.0)


def test_stationary_phase_flat_aperture_diffraction() -> None:
    profile = Profile(np.linspace(-50, 50, 1001), np.zeros(1001), coordinate_unit="mm", value_unit="nm")
    config = parameters(source_size_kind="point", pupil_samples=512, detector_bins=501, photon_energy_kev=10)
    result = stationary_phase(profile, config)
    wavelength = 1.239841984e-9 / 10
    expected = 0.8859 * wavelength * 0.5 / (0.1 * np.sin(0.003)) * 1e6
    assert np.isclose(result.ideal_fwhm_um, expected, rtol=0.2)


def test_stationary_phase_height_error_changes_profile() -> None:
    x = np.linspace(-50, 50, 1001)
    profile = Profile(x, 10 * np.sin(2 * np.pi * x / 10), coordinate_unit="mm", value_unit="nm")
    result = stationary_phase(profile, parameters(pupil_samples=512, detector_bins=501))
    assert not np.allclose(result.ideal, result.with_error)
    assert np.max(result.ideal) == 1.0
    assert np.max(result.with_error) == 1.0


def test_fresnel_kirchhoff_zero_error_matches_ideal() -> None:
    profile = Profile(np.linspace(-50, 50, 1001), np.zeros(1001), coordinate_unit="mm", value_unit="nm")
    result = fresnel_kirchhoff(profile, parameters(pupil_samples=512, detector_bins=501))
    assert result.method == "Fresnel–Kirchhoff"
    np.testing.assert_allclose(result.ideal, result.with_error, rtol=1e-10, atol=1e-10)
    assert np.isclose(result.peak_intensity_ratio, 1.0)


def test_fresnel_kirchhoff_sn2_diffraction_width() -> None:
    profile = Profile(np.linspace(-20, 20, 1001), np.zeros(1001), coordinate_unit="mm", value_unit="nm")
    config = parameters(p_m=60, q_m=0.06, theta_mrad=3, mirror_length_mm=40, photon_energy_kev=15, pupil_samples=1024, detector_bins=1001, detector_half_range_um=0.5)
    result = fresnel_kirchhoff(profile, config)
    assert np.isclose(result.ideal_fwhm_um, 0.03882, rtol=0.25)


def test_fresnel_kirchhoff_preserves_peak_loss() -> None:
    x = np.linspace(-20, 20, 1001)
    profile = Profile(x, 2 * np.sin(2 * np.pi * x / 2), coordinate_unit="mm", value_unit="nm")
    result = fresnel_kirchhoff(profile, parameters(pupil_samples=512, detector_bins=501))
    assert result.peak_intensity_ratio != 1.0
    assert np.max(result.ideal) == pytest.approx(1.0)
    assert np.max(result.with_error) == pytest.approx(1.0)
    assert result.normalization == "independent_peak"


def test_hybrid_zero_error_matches_ideal() -> None:
    profile = Profile(np.linspace(-50, 50, 1001), np.zeros(1001), coordinate_unit="mm", value_unit="nm")
    result = hybrid(profile, parameters(source_size_kind="gaussian", source_sigma_um=5, pupil_samples=1024, photon_energy_kev=10))
    assert result.method == "Hybrid"
    np.testing.assert_allclose(result.ideal, result.with_error, atol=1e-12)
    assert np.max(result.ideal) == 1.0
    assert np.isclose(result.peak_intensity_ratio, 1.0)


def test_hybrid_flat_mirror_has_projected_aperture_diffraction_width() -> None:
    profile = Profile(np.linspace(-50, 50, 1001), np.zeros(1001), coordinate_unit="mm", value_unit="nm")
    config = parameters(source_size_kind="point", source_sigma_um=0, pupil_samples=2048, photon_energy_kev=10)
    result = hybrid(profile, config)
    wavelength = 1.239841984e-9 / 10
    projected_width = 0.1 * np.sin(0.003)
    expected_fwhm_um = 0.8859 * wavelength * 0.5 / projected_width * 1e6
    assert np.isclose(result.ideal_fwhm_um, expected_fwhm_um, rtol=0.15)


def test_hybrid_sinusoid_satellite_spacing() -> None:
    x = np.linspace(-50, 50, 4097)
    profile = Profile(x, 2 * np.sin(2 * np.pi * x / 10), coordinate_unit="mm", value_unit="nm", kind="height")
    config = parameters(source_size_kind="point", source_sigma_um=0, pupil_samples=32768, photon_energy_kev=10, ray_count=300000)
    result = hybrid(profile, config)
    from scipy.signal import find_peaks
    peaks, properties = find_peaks(result.with_error, prominence=1e-4)
    coordinates = result.coordinates_um[peaks]
    expected = (1.239841984e-10 * 0.5 / (0.01 * np.sin(0.003))) * 1e6
    positive = coordinates[coordinates > expected * 0.5]
    assert positive.size > 0
    assert np.min(np.abs(positive - expected)) < 0.15 * expected


def test_hybrid_respects_detector_half_range() -> None:
    profile = Profile(np.linspace(-50, 50, 1001), np.zeros(1001), coordinate_unit="mm", value_unit="nm", kind="height")
    result = hybrid(profile, parameters(pupil_samples=512, hybrid_fft_samples=4096, detector_half_range_um=5, ray_count=10000))
    assert np.isclose(result.coordinates_um[0], -5)
    assert np.isclose(result.coordinates_um[-1], 5)


def test_hybrid_detector_range_contains_pitch_shift_when_requested() -> None:
    profile = Profile(np.linspace(-50, 50, 1001), np.zeros(1001), coordinate_unit="mm", value_unit="nm", kind="height")
    result = simulate(profile, "Hybrid", parameters(delta_theta_mrad=0.1, hybrid_fft_samples=4096, detector_half_range_um=150, ray_count=20000), "misalignment")
    centroid = np.sum(result.coordinates_um * result.with_misalignment) / np.sum(result.with_misalignment)
    assert np.isclose(abs(centroid), 100, rtol=0.05)


def test_hybrid_height_error_changes_diffraction_profile() -> None:
    x = np.linspace(-50, 50, 1001)
    profile = Profile(x, 10 * np.sin(2 * np.pi * x / 10), coordinate_unit="mm", value_unit="nm")
    result = hybrid(profile, parameters(pupil_samples=1024, photon_energy_kev=10))
    assert not np.allclose(result.ideal, result.with_error)
    assert np.all(np.isfinite(result.with_error))


def test_smoothed_profile_runs_simulation() -> None:
    x = np.linspace(-50, 50, 1001)
    profile = Profile(x, 10 * np.sin(2 * np.pi * x / 10), coordinate_unit="mm", value_unit="nm")
    smoothed = gaussian_smooth_profile(profile, 1.0)
    result = ray_mapping(smoothed, parameters())
    assert result.method == "Ray mapping"
    assert np.all(np.isfinite(result.with_error))


def test_converted_profiles_run_simulation() -> None:
    x = np.linspace(-50, 50, 1001)
    height = Profile(x, 10 * np.sin(2 * np.pi * x / 20), coordinate_unit="mm", value_unit="nm", kind="height")
    slope = height_to_slope_profile(height)
    restored = slope_to_height_profile(slope)
    slope_result = ray_mapping(slope, parameters(input_kind="slope"))
    height_result = ray_mapping(restored, parameters(input_kind="height"))
    assert np.all(np.isfinite(slope_result.with_error))
    assert np.all(np.isfinite(height_result.with_error))
    assert np.isclose(slope_result.error_rms_um, height_result.error_rms_um, rtol=0.02)


def test_hybrid_configuration_fields_round_trip(tmp_path) -> None:
    path = tmp_path / "hybrid.json"
    save_simulation_config(path, {"method": "Hybrid", "photon_energy_kev": "8", "pupil_samples": "2048", "hybrid_fft_samples": "1e5"})
    loaded = load_simulation_config(path)
    assert loaded["method"] == "Hybrid"
    assert loaded["photon_energy_kev"] == "8"
    assert loaded["pupil_samples"] == "2048"
    assert loaded["hybrid_fft_samples"] == "1e5"


def test_scientific_notation_sample_counts_in_config(tmp_path) -> None:
    path = tmp_path / "samples.json"
    save_simulation_config(path, {"ray_count": "2e5", "pupil_samples": "4.096e3", "hybrid_fft_samples": "1e5"})
    loaded = load_simulation_config(path)
    assert int(float(loaded["ray_count"])) == 200000
    assert int(float(loaded["pupil_samples"])) == 4096
    assert int(float(loaded["hybrid_fft_samples"])) == 100000


def test_stationary_phase_respects_detector_half_range() -> None:
    profile = Profile(np.linspace(-50, 50, 1001), np.zeros(1001), coordinate_unit="mm", value_unit="nm")
    result = stationary_phase(profile, parameters(pupil_samples=256, detector_bins=101, detector_half_range_um=2.5))
    assert np.isclose(result.coordinates_um[0], -2.5)
    assert np.isclose(result.coordinates_um[-1], 2.5)


@pytest.mark.parametrize("method", ["Ray mapping", "Ray tracing", "Hybrid", "Stationary phase", "Fresnel–Kirchhoff"])
def test_global_detector_half_range_for_all_methods(method: str) -> None:
    profile = Profile(np.linspace(-20, 20, 201), np.zeros(201), coordinate_unit="mm", value_unit="nm", kind="height")
    result = simulate(profile, method, parameters(detector_half_range_um=3, ray_count=5000, pupil_samples=128, hybrid_fft_samples=512, detector_bins=101), "focus")
    assert np.isclose(result.coordinates_um[0], -3)
    assert np.isclose(result.coordinates_um[-1], 3)


def test_mirror_length_is_capped_to_profile_range() -> None:
    profile = Profile(np.linspace(-40, 40, 801), np.zeros(801), coordinate_unit="mm", value_unit="nm")
    result = ray_mapping(profile, parameters(mirror_length_mm=120, divergence_width_urad=0))
    assert np.isclose(result.effective_mirror_length_mm, 80)
    expected_acceptance = 0.08 * np.sin(0.003) / 30 * 1e6
    assert np.isclose(result.effective_divergence_urad, expected_acceptance)


def test_requested_shorter_mirror_sets_zero_divergence_acceptance() -> None:
    profile = Profile(np.linspace(-50, 50, 1001), np.zeros(1001), coordinate_unit="mm", value_unit="nm")
    result = ray_mapping(profile, parameters(mirror_length_mm=20, divergence_width_urad=0))
    assert np.isclose(result.effective_mirror_length_mm, 20)
    expected_acceptance = 0.02 * np.sin(0.003) / 30 * 1e6
    assert np.isclose(result.effective_divergence_urad, expected_acceptance)


def test_simulation_configuration_round_trip(tmp_path) -> None:
    path = tmp_path / "simulation.json"
    values = {"p_m": "42", "q_m": "0.75", "input_kind": "slope", "coordinate_unit": "mm", "value_unit": "urad"}
    save_simulation_config(path, values)
    loaded = load_simulation_config(path)
    assert loaded["p_m"] == "42"
    assert loaded["q_m"] == "0.75"
    assert loaded["input_kind"] == "slope"
    assert loaded["ray_count"] == "200000"


def test_misalignment_configuration_round_trip(tmp_path) -> None:
    path = tmp_path / "misalignment.json"
    save_simulation_config(path, {"delta_p_m": "0.1", "delta_q_m": "-0.01", "delta_theta_mrad": "0.2"})
    loaded = load_simulation_config(path)
    assert loaded["delta_p_m"] == "0.1"
    assert loaded["delta_q_m"] == "-0.01"
    assert loaded["delta_theta_mrad"] == "0.2"


def test_combined_configuration_writes_and_loads_file(tmp_path) -> None:
    path = tmp_path / "combined.json"
    save_combined_config(path, {"p_m": "42"}, {"fit_p": "67", "fit_fix_p": True})
    assert path.is_file()
    simulation, analysis = load_combined_config(path)
    assert simulation["p_m"] == "42"
    assert simulation["q_m"] == "0.5"
    assert analysis["fit_p"] == "67"
    assert analysis["fit_fix_p"] is True


def test_misalignment_parameter_validation() -> None:
    with pytest.raises(ValueError, match="physical"):
        parameters(delta_q_m=-0.5)
    with pytest.raises(ValueError, match="infinite"):
        parameters(p_m=np.inf, delta_p_m=1)


@pytest.mark.parametrize("method", ["Ray mapping", "Ray tracing", "Hybrid", "Stationary phase", "Fresnel–Kirchhoff"])
def test_zero_misalignment_is_explicitly_equivalent(method: str) -> None:
    profile = Profile(np.linspace(-20, 20, 201), np.zeros(201), coordinate_unit="mm", value_unit="nm", kind="height")
    base = parameters(ray_count=5000, pupil_samples=128, hybrid_fft_samples=512, detector_bins=101)
    explicit = parameters(delta_p_m=0, delta_q_m=0, delta_theta_mrad=0, ray_count=5000, pupil_samples=128, hybrid_fft_samples=512, detector_bins=101)
    first = simulate(profile, method, base)
    second = simulate(profile, method, explicit)
    np.testing.assert_allclose(first.coordinates_um, second.coordinates_um)
    np.testing.assert_allclose(first.ideal, second.ideal)


def test_misaligned_zero_error_ray_trace_changes_ideal_but_matches_error() -> None:
    profile = Profile(np.linspace(-50, 50, 501), np.zeros(501), coordinate_unit="mm", value_unit="nm", kind="height")
    aligned = ray_tracing(profile, parameters(ray_count=20000))
    shifted = ray_tracing(profile, parameters(delta_q_m=0.02, ray_count=20000))
    np.testing.assert_allclose(shifted.ideal, shifted.with_error)
    assert shifted.ideal_rms_um > aligned.ideal_rms_um


def test_delta_theta_is_mirror_pitch_in_exact_ray_trace() -> None:
    profile = Profile(np.linspace(-50, 50, 1001), np.zeros(1001), coordinate_unit="mm", value_unit="nm", kind="height")
    delta_mrad = 0.1
    result = ray_tracing(profile, parameters(delta_theta_mrad=delta_mrad, ray_count=100000))
    centroid = np.sum(result.coordinates_um * result.ideal) / np.sum(result.ideal)
    expected_um = 2.0 * 0.5 * delta_mrad * 1e-3 * 1e6
    assert np.isclose(abs(centroid), expected_um, rtol=0.05)


def test_delta_theta_moves_hybrid_ideal_focus() -> None:
    profile = Profile(np.linspace(-50, 50, 1001), np.zeros(1001), coordinate_unit="mm", value_unit="nm", kind="height")
    result = simulate(profile, "Hybrid", parameters(delta_theta_mrad=0.1, ray_count=100000, hybrid_fft_samples=4096), "misalignment")
    centroid = np.sum(result.coordinates_um * result.with_misalignment) / np.sum(result.with_misalignment)
    assert abs(centroid) > 50.0


def test_delta_theta_ray_mapping_has_shift_and_aberration() -> None:
    profile = Profile(np.linspace(-50, 50, 1001), np.zeros(1001), coordinate_unit="mm", value_unit="nm", kind="height")
    aligned = ray_mapping(profile, parameters(ray_count=100000))
    pitched = ray_mapping(profile, parameters(delta_theta_mrad=0.1, ray_count=100000))
    centroid = np.sum(pitched.coordinates_um * pitched.ideal) / np.sum(pitched.ideal)
    assert np.isclose(abs(centroid), 100.0, rtol=0.08)
    assert pitched.ideal_rms_um > aligned.ideal_rms_um


def test_delta_theta_moves_and_broadens_kirchhoff_focus() -> None:
    profile = Profile(np.linspace(-50, 50, 1001), np.zeros(1001), coordinate_unit="mm", value_unit="nm", kind="height")
    aligned = fresnel_kirchhoff(profile, parameters(pupil_samples=512, detector_half_range_um=150))
    pitched = fresnel_kirchhoff(profile, parameters(delta_theta_mrad=0.1, pupil_samples=512, detector_half_range_um=150))
    centroid = np.sum(pitched.coordinates_um * pitched.ideal) / np.sum(pitched.ideal)
    assert np.isclose(abs(centroid), 100.0, rtol=0.1)
    assert pitched.ideal_rms_um > aligned.ideal_rms_um


def test_four_case_simulation_profiles() -> None:
    x = np.linspace(-50, 50, 501)
    profile = Profile(x, 10 * np.sin(2 * np.pi * x / 20), coordinate_unit="mm", value_unit="nm", kind="height")
    result = simulate(profile, "Ray tracing", parameters(delta_q_m=0.02, ray_count=20000))
    assert result.with_misalignment is not None
    assert result.with_misalignment_and_error is not None
    assert result.coordinates_um.shape == result.ideal.shape == result.with_error.shape == result.with_misalignment.shape == result.with_misalignment_and_error.shape
    assert not np.allclose(result.ideal, result.with_misalignment)
    assert not np.allclose(result.with_misalignment, result.with_misalignment_and_error)


def test_simulation_comparison_modes() -> None:
    profile = Profile(np.linspace(-20, 20, 201), np.zeros(201), coordinate_unit="mm", value_unit="nm", kind="height")
    config = parameters(delta_q_m=0.01, ray_count=5000)
    focus = simulate(profile, "Ray tracing", config, "focus")
    misalignment = simulate(profile, "Ray tracing", config, "misalignment")
    full = simulate(profile, "Ray tracing", config, "full")
    assert focus.comparison_mode == "focus" and focus.with_misalignment is None
    assert misalignment.comparison_mode == "misalignment" and misalignment.with_misalignment is not None and misalignment.with_misalignment_and_error is None
    assert full.comparison_mode == "full" and full.with_misalignment_and_error is not None


def test_misalignment_mode_export_round_trip(tmp_path) -> None:
    profile = Profile(np.linspace(-20, 20, 201), np.zeros(201), coordinate_unit="mm", value_unit="nm", kind="height")
    result = simulate(profile, "Ray tracing", parameters(delta_q_m=0.01, ray_count=5000), "misalignment")
    path = tmp_path / "misalignment.csv"
    save_simulation_result(result, path)
    loaded = load_datasets(path)
    assert len(loaded) == 3
    np.testing.assert_allclose(loaded[2].values, result.with_misalignment)


def test_save_simulation_result_csv_and_hdf5(tmp_path) -> None:
    profile = Profile(np.linspace(-10, 10, 201), np.zeros(201), coordinate_unit="mm", value_unit="nm")
    result = ray_mapping(profile, parameters(source_size_kind="gaussian", source_sigma_um=5))
    csv_path = tmp_path / "profiles.csv"
    h5_path = tmp_path / "profiles.h5"
    save_simulation_result(result, csv_path)
    save_simulation_result(result, h5_path)
    table = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    np.testing.assert_allclose(table[:, 0], result.coordinates_um)
    np.testing.assert_allclose(table[:, 1], result.ideal)
    np.testing.assert_allclose(table[:, 2], result.with_error)
    import h5py
    with h5py.File(h5_path, "r") as stream:
        np.testing.assert_allclose(stream["coordinates_um"], result.coordinates_um)
        np.testing.assert_allclose(stream["ideal_intensity"], result.ideal)
        np.testing.assert_allclose(stream["with_error_intensity"], result.with_error)
        assert stream.attrs["method"] == "Ray mapping"


def test_saved_simulation_profiles_load_back(tmp_path) -> None:
    profile = Profile(np.linspace(-10, 10, 201), np.zeros(201), coordinate_unit="mm", value_unit="nm")
    result = ray_mapping(profile, parameters(source_size_kind="gaussian", source_sigma_um=5))
    for suffix in (".csv", ".txt", ".h5"):
        path = tmp_path / f"profiles{suffix}"
        save_simulation_result(result, path)
        loaded = load_datasets(path)
        assert len(loaded) == 2
        np.testing.assert_allclose(loaded[0].coordinates, result.coordinates_um)
        np.testing.assert_allclose(loaded[0].values, result.ideal)
        np.testing.assert_allclose(loaded[1].values, result.with_error)


def test_saved_four_case_profiles_load_back(tmp_path) -> None:
    profile = Profile(np.linspace(-20, 20, 201), np.zeros(201), coordinate_unit="mm", value_unit="nm", kind="height")
    result = simulate(profile, "Ray tracing", parameters(delta_q_m=0.01, ray_count=5000))
    for suffix in (".csv", ".h5"):
        path = tmp_path / f"four{suffix}"
        save_simulation_result(result, path)
        loaded = load_datasets(path)
        assert len(loaded) == 4
        np.testing.assert_allclose(loaded[2].values, result.with_misalignment)
        np.testing.assert_allclose(loaded[3].values, result.with_misalignment_and_error)


def test_exact_conic_rejects_coordinates_outside_domain() -> None:
    with pytest.raises(ValueError, match="conic domain"):
        exact_conic_sag_slope(np.array([0.6]), np.inf, 0.5, 0.003)


def test_fresnel_kirchhoff_parallel_incident_field_is_finite() -> None:
    profile = Profile(np.linspace(-20, 20, 401), np.zeros(401), coordinate_unit="mm", value_unit="nm", kind="height")
    result = fresnel_kirchhoff(profile, parameters(p_m=np.inf, pupil_samples=256, detector_bins=201))
    assert np.all(np.isfinite(result.ideal))
    assert np.max(result.ideal) == pytest.approx(1.0)


@pytest.mark.parametrize("method", ["Ray mapping", "Ray tracing", "Hybrid", "Stationary phase", "Fresnel–Kirchhoff"])
def test_detector_offset_is_supported_by_all_methods(method: str) -> None:
    profile = Profile(np.linspace(-20, 20, 401), np.zeros(401), coordinate_unit="mm", value_unit="nm", kind="height")
    base = parameters(source_size_kind="gaussian", source_sigma_um=10, ray_count=5000, pupil_samples=128, hybrid_fft_samples=512, detector_bins=101, detector_half_range_um=3)
    offset = parameters(source_size_kind="gaussian", source_sigma_um=10, ray_count=5000, pupil_samples=128, hybrid_fft_samples=512, detector_bins=101, detector_half_range_um=3, detector_offset_um=10000)
    first = simulate(profile, method, base, "focus")
    second = simulate(profile, method, offset, "focus")
    assert np.all(np.isfinite(second.ideal))
    assert not np.array_equal(first.ideal, second.ideal)


def test_detector_crop_reports_captured_power() -> None:
    x = np.linspace(-50, 50, 1001)
    profile = Profile(x, 100 * np.sin(2 * np.pi * x / 10), coordinate_unit="mm", value_unit="nm", kind="height")
    result = simulate(profile, "Ray mapping", parameters(detector_half_range_um=0.2), "focus")
    assert 0.0 < result.error_captured_power < 1.0
    assert result.normalization == "independent_peak"


@pytest.mark.parametrize("method", ["Ray mapping", "Ray tracing", "Hybrid", "Stationary phase", "Fresnel–Kirchhoff"])
def test_all_methods_report_actual_sample_counts_and_quality(method: str) -> None:
    profile = Profile(np.linspace(-20, 20, 401), np.zeros(401), coordinate_unit="mm", value_unit="nm", kind="height")
    result = simulate(profile, method, parameters(ray_count=10000, pupil_samples=512, hybrid_fft_samples=1024, detector_bins=101), "focus")
    assert result.actual_detector_samples == result.coordinates_um.size
    assert result.actual_sample_count > 0
    assert result.numerical_quality in ("good", "warning")
    assert result.warning_text == "\n".join(result.quality_warnings)


def test_sampling_diagnostics_distinguish_adequate_and_inadequate_runs() -> None:
    profile = Profile(np.linspace(-50, 50, 501), np.zeros(501), coordinate_unit="mm", value_unit="nm", kind="height")
    adequate = ray_mapping(profile, parameters(ray_count=50000, detector_bins=301, source_size_kind="gaussian", source_sigma_um=10))
    inadequate = stationary_phase(profile, parameters(pupil_samples=128, detector_bins=101))
    assert adequate.sampling_adequate
    assert not inadequate.sampling_adequate
    assert "only 128 pupil samples" in inadequate.warning_text


def test_clipping_diagnostics_report_power_and_boundary_intensity() -> None:
    x = np.linspace(-50, 50, 1001)
    profile = Profile(x, 100 * np.sin(2 * np.pi * x / 10), coordinate_unit="mm", value_unit="nm", kind="height")
    result = simulate(profile, "Ray mapping", parameters(detector_half_range_um=0.2, ray_count=50000), "focus")
    assert result.error_captured_power < 0.99
    assert result.boundary_intensity_ratio > 1e-3
    assert "Captured-power warning" in result.warning_text
    assert "Boundary intensity warning" in result.warning_text


def test_flat_aperture_reference_benchmark_and_diagnostics() -> None:
    profile = Profile(np.linspace(-50, 50, 1001), np.zeros(1001), coordinate_unit="mm", value_unit="nm", kind="height")
    result = stationary_phase(profile, parameters(source_size_kind="point", pupil_samples=1024, detector_bins=1001, photon_energy_kev=10))
    wavelength = 1.239841984e-9 / 10
    expected_fwhm_um = 0.8859 * wavelength * 0.5 / (0.1 * np.sin(0.003)) * 1e6
    assert np.isclose(result.ideal_fwhm_um, expected_fwhm_um, rtol=0.2)
    assert result.actual_pupil_samples == 1024
    assert result.samples_per_fwhm >= 4


def test_ellipse_fit_reports_conditioning_diagnostics() -> None:
    x_mm = np.linspace(-20, 20, 201)
    values = ellipse_slope_model(x_mm * 1e-3, 0.0, 0.0, 30.0, 0.5, 0.003) * 1e6
    profile = Profile(x_mm, values, "slope", "mm", "µrad", "slope")
    result = fit_ellipse_profile(profile, 30.0, 0.5, 3.0, True, True, True, -15, 15)
    assert result.parameter_count == 2
    assert result.degrees_of_freedom == result.sample_count - result.parameter_count
    assert result.condition_number >= 1.0
