import numpy as np
import pytest
from scipy.signal import find_peaks

from mirrorsuite.simulation import (
    RayMappingParameters,
    exact_conic_sag_slope,
    fresnel_kirchhoff,
    hybrid,
    photon_wavelength_m,
    ray_mapping,
    ray_tracing,
    stationary_phase,
)
from mirrorsuite.surface import Profile, calculate_psd, strehl_ratio


HC_KEV_M = 1.239841984e-9
SINC_SQUARED_FWHM = 0.8858929413789047
GAUSSIAN_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))


@pytest.fixture
def flat_mirror() -> Profile:
    return Profile(np.linspace(-40.0, 40.0, 801), np.zeros(801), "flat", "mm", "nm", "height")


def configuration(**changes) -> RayMappingParameters:
    values = dict(
        p_m=30.0,
        q_m=0.5,
        theta_mrad=3.0,
        source_size_kind="point",
        ray_count=30000,
        detector_bins=501,
        pupil_samples=512,
        hybrid_fft_samples=4096,
    )
    values.update(changes)
    return RayMappingParameters(**values)


def centroid(result) -> float:
    return float(np.sum(result.coordinates_um * result.ideal) / np.sum(result.ideal))


@pytest.mark.parametrize("method", [stationary_phase, fresnel_kirchhoff, hybrid])
def test_flat_projected_aperture_matches_analytic_diffraction(method, flat_mirror: Profile) -> None:
    length_m = 0.08
    energy_kev = 12.0
    theta_rad = 0.003
    q_m = 0.5
    expected_um = SINC_SQUARED_FWHM * HC_KEV_M / energy_kev * q_m / (length_m * np.sin(theta_rad)) * 1e6
    result = method(flat_mirror, configuration(photon_energy_kev=energy_kev))
    assert result.ideal_fwhm_um == pytest.approx(expected_um, rel=0.22)


def test_diffraction_width_scales_linearly_with_wavelength(flat_mirror: Profile) -> None:
    low_energy = stationary_phase(flat_mirror, configuration(photon_energy_kev=8.0))
    high_energy = stationary_phase(flat_mirror, configuration(photon_energy_kev=16.0))
    assert low_energy.ideal_fwhm_um / high_energy.ideal_fwhm_um == pytest.approx(2.0, rel=0.08)


@pytest.mark.parametrize("method", [ray_mapping, ray_tracing])
def test_finite_gaussian_source_obeys_geometric_demagnification(method, flat_mirror: Profile) -> None:
    source_sigma_um = 18.0
    p_m = 25.0
    q_m = 0.4
    expected_sigma_um = source_sigma_um * q_m / p_m
    result = method(
        flat_mirror,
        configuration(
            p_m=p_m,
            q_m=q_m,
            source_size_kind="gaussian",
            source_sigma_um=source_sigma_um,
            divergence_kind="gaussian",
            divergence_width_urad=2.0,
            ray_count=50000,
        ),
    )
    assert result.ideal_gaussian_sigma_um == pytest.approx(expected_sigma_um, rel=0.12)
    assert result.ideal_gaussian_fwhm_um == pytest.approx(GAUSSIAN_FWHM * expected_sigma_um, rel=0.12)


@pytest.mark.parametrize("method", [ray_mapping, ray_tracing, stationary_phase, fresnel_kirchhoff])
def test_mirror_pitch_moves_focus_by_twice_angle_times_q(method, flat_mirror: Profile) -> None:
    pitch_mrad = 0.04
    q_m = 0.5
    expected_um = 2.0 * q_m * pitch_mrad * 1e-3 * 1e6
    result = method(
        flat_mirror,
        configuration(
            q_m=q_m,
            delta_theta_mrad=pitch_mrad,
            detector_half_range_um=70.0,
            ray_count=50000,
        ),
    )
    assert abs(centroid(result)) == pytest.approx(expected_um, rel=0.12)


def test_sinusoidal_height_error_has_grating_equation_satellites() -> None:
    period_m = 0.01
    energy_kev = 10.0
    q_m = 0.5
    theta_rad = 0.003
    x_mm = np.linspace(-40.0, 40.0, 2049)
    profile = Profile(x_mm, 2.0 * np.sin(2.0 * np.pi * x_mm / (period_m * 1e3)), "sinusoid", "mm", "nm", "height")
    result = hybrid(
        profile,
        configuration(
            q_m=q_m,
            theta_mrad=theta_rad * 1e3,
            photon_energy_kev=energy_kev,
            ray_count=50000,
            hybrid_fft_samples=8192,
        ),
    )
    expected_um = photon_wavelength_m(energy_kev) * q_m / (period_m * np.sin(theta_rad)) * 1e6
    peaks, _ = find_peaks(result.with_error, prominence=1e-4)
    positive = result.coordinates_um[peaks][result.coordinates_um[peaks] > 0.5 * expected_um]
    assert positive.size
    assert positive[np.argmin(abs(positive - expected_um))] == pytest.approx(expected_um, rel=0.12)


def test_ellipse_sag_has_constant_two_focus_optical_path() -> None:
    p_m = 30.0
    q_m = 0.5
    theta_rad = 0.003
    longitudinal = np.linspace(-0.04, 0.04, 401)
    sag, _ = exact_conic_sag_slope(longitudinal, p_m, q_m, theta_rad)
    source = np.array([-p_m * np.cos(theta_rad), p_m * np.sin(theta_rad)])
    focus = np.array([q_m * np.cos(theta_rad), q_m * np.sin(theta_rad)])
    points = np.column_stack((longitudinal, sag))
    optical_path = np.linalg.norm(points - source, axis=1) + np.linalg.norm(points - focus, axis=1)
    np.testing.assert_allclose(optical_path, p_m + q_m, rtol=0.0, atol=2e-13)


@pytest.mark.parametrize("sample_count", [1000, 1001])
def test_single_fourier_mode_psd_parseval_and_weak_error_strehl(sample_count: int) -> None:
    spacing_mm = 0.02
    mode = 20
    amplitude_nm = 0.35
    x_mm = np.arange(sample_count) * spacing_mm
    frequency_per_mm = mode / (sample_count * spacing_mm)
    values_nm = amplitude_nm * np.cos(2.0 * np.pi * frequency_per_mm * x_mm + 0.37)
    profile = Profile(x_mm, values_nm, "fourier_mode", "mm", "nm", "height")
    psd = calculate_psd(profile)
    df = 1.0 / (sample_count * spacing_mm)
    expected_variance_nm2 = amplitude_nm**2 / 2.0
    assert np.sum(psd.values) * df == pytest.approx(expected_variance_nm2, rel=2e-13)

    energy_kev = 10.0
    grazing_mrad = 3.0
    image_urad = 1.0
    measured, width_mm = strehl_ratio(psd, energy_kev, grazing_mrad, image_urad)
    wavelength_mm = HC_KEV_M / energy_kev * 1e3
    variance_mm2 = expected_variance_nm2 * 1e-12
    filtered_variance = variance_mm2 * (1.0 - np.exp(-(width_mm * frequency_per_mm) ** 2))
    phase_variance = (4.0 * np.pi * np.sin(grazing_mrad * 1e-3) / wavelength_mm) ** 2 * filtered_variance
    expected = np.exp(-phase_variance)
    assert phase_variance < 0.02
    assert measured == pytest.approx(expected, rel=3e-8, abs=2e-12)
