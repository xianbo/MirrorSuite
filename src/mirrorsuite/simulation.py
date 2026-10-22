from dataclasses import dataclass, replace
import json
import warnings
from pathlib import Path
from typing import Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import OptimizeWarning, curve_fit, minimize
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.signal import fftconvolve

from .surface import Profile

FloatArray = NDArray[np.float64]

SIMULATION_CONFIG_DEFAULTS = {
    "method": "Ray mapping",
    "input_kind": "height",
    "source_size_kind": "point",
    "source_sigma_um": "5",
    "divergence_kind": "uniform",
    "divergence_width_urad": "0",
    "p_m": "30",
    "q_m": "0.5",
    "theta_mrad": "3",
    "delta_p_m": "0",
    "delta_q_m": "0",
    "delta_theta_mrad": "0",
    "mirror_length_mm": "0",
    "coordinate_unit": "",
    "value_unit": "",
    "ray_count": "200000",
    "photon_energy_kev": "10",
    "pupil_samples": "4096",
    "hybrid_fft_samples": "100000",
    "detector_offset_um": "0",
    "detector_half_range_um": "0",
}


def save_simulation_config(path, values: dict) -> None:
    config = {key: str(values.get(key, default)) for key, default in SIMULATION_CONFIG_DEFAULTS.items()}
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.tmp")
    temporary.write_text(json.dumps(config, indent=2), encoding="utf-8")
    temporary.replace(destination)


def load_simulation_config(path) -> dict:
    source = Path(path)
    if not source.exists():
        return dict(SIMULATION_CONFIG_DEFAULTS)
    content = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError("Simulation configuration must be a JSON object")
    config = dict(SIMULATION_CONFIG_DEFAULTS)
    for key in config:
        if key in content:
            config[key] = str(content[key])
    if config["method"] not in ("Ray mapping", "Ray tracing", "Hybrid", "Stationary phase", "Fresnel–Kirchhoff"):
        raise ValueError("Invalid simulation method in configuration")
    if config["input_kind"] not in ("height", "slope"):
        raise ValueError("Invalid profile input type in configuration")
    if config["source_size_kind"] not in ("point", "gaussian"):
        raise ValueError("Invalid source size type in configuration")
    if config["divergence_kind"] not in ("uniform", "gaussian"):
        raise ValueError("Invalid divergence type in configuration")
    for key in ("source_sigma_um", "divergence_width_urad", "q_m", "theta_mrad", "delta_p_m", "delta_q_m", "delta_theta_mrad", "mirror_length_mm", "photon_energy_kev", "detector_offset_um", "detector_half_range_um"):
        if not np.isfinite(float(config[key])):
            raise ValueError(f"Invalid numeric value for {key}")
    if not (np.isfinite(float(config["p_m"])) or np.isinf(float(config["p_m"])) and float(config["p_m"]) > 0):
        raise ValueError("p_m must be positive or inf")
    if int(float(config["ray_count"])) < 1000:
        raise ValueError("Ray count in configuration must be at least 1000")
    if int(float(config["pupil_samples"])) < 128:
        raise ValueError("Pupil sample count must be at least 128")
    if int(float(config["hybrid_fft_samples"])) < 128:
        raise ValueError("Hybrid FFT sample count must be at least 128")
    return config


def save_combined_config(path, simulation: dict, analysis: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = {"version": 1, "simulation": simulation, "analysis": analysis}
    temporary = destination.with_name(f"{destination.name}.tmp")
    temporary.write_text(json.dumps(content, indent=2), encoding="utf-8")
    temporary.replace(destination)


def load_combined_config(path) -> Tuple[dict, dict]:
    content = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(content, dict) or not isinstance(content.get("simulation"), dict) or not isinstance(content.get("analysis"), dict):
        raise ValueError("Configuration must contain simulation and analysis objects")
    simulation = dict(SIMULATION_CONFIG_DEFAULTS)
    simulation.update({key: str(content["simulation"][key]) for key in simulation if key in content["simulation"]})
    return simulation, content["analysis"]


@dataclass(frozen=True)
class RayMappingParameters:
    p_m: float
    q_m: float
    theta_mrad: float
    delta_p_m: float = 0.0
    delta_q_m: float = 0.0
    delta_theta_mrad: float = 0.0
    mirror_length_mm: float = 0.0
    input_kind: str = "height"
    source_size_kind: str = "point"
    source_sigma_um: float = 0.0
    divergence_kind: str = "uniform"
    divergence_width_urad: float = 0.0
    ray_count: int = 200000
    detector_bins: int = 501
    random_seed: int = 1729
    photon_energy_kev: float = 10.0
    pupil_samples: int = 4096
    hybrid_fft_samples: int = 100000
    detector_offset_um: float = 0.0
    detector_half_range_um: float = 0.0

    def __post_init__(self) -> None:
        numeric = (self.p_m, self.q_m, self.theta_mrad, self.delta_p_m, self.delta_q_m, self.delta_theta_mrad, self.mirror_length_mm, self.source_sigma_um, self.divergence_width_urad, self.photon_energy_kev, self.detector_offset_um, self.detector_half_range_um)
        if not all(np.isfinite(value) for value in numeric[1:]) or not (np.isfinite(self.p_m) or np.isposinf(self.p_m)):
            raise ValueError("Simulation parameters must be finite")
        if self.p_m <= 0 or self.q_m <= 0 or self.theta_mrad <= 0:
            raise ValueError("p, q, and grazing angle must be positive")
        if np.isposinf(self.p_m) and self.delta_p_m != 0:
            raise ValueError("delta p must be zero when p is infinite")
        if self.actual_p_m <= 0 or self.actual_q_m <= 0 or not 0 < self.incident_theta_rad < np.pi / 2 or not 0 < self.outgoing_theta_rad < np.pi / 2:
            raise ValueError("Misalignment must leave physical p, q, and grazing angle positive")
        if self.source_sigma_um < 0 or self.divergence_width_urad < 0:
            raise ValueError("Source and divergence widths cannot be negative")
        if self.mirror_length_mm < 0:
            raise ValueError("Mirror length cannot be negative")
        if self.input_kind not in ("height", "slope"):
            raise ValueError("Input type must be height or slope")
        if self.source_size_kind not in ("point", "gaussian"):
            raise ValueError("Source size must be point or Gaussian")
        if self.divergence_kind not in ("uniform", "gaussian"):
            raise ValueError("Divergence must be uniform or Gaussian")
        if self.ray_count < 1000 or self.detector_bins < 51:
            raise ValueError("Use at least 1000 rays and 51 detector bins")
        if self.photon_energy_kev <= 0:
            raise ValueError("Photon energy must be positive")
        if self.pupil_samples < 128:
            raise ValueError("Use at least 128 pupil samples")
        if self.hybrid_fft_samples < 128:
            raise ValueError("Use at least 128 Hybrid FFT samples")
        if self.detector_half_range_um < 0:
            raise ValueError("Detector half-range cannot be negative")

    @property
    def actual_p_m(self) -> float:
        return self.p_m if np.isposinf(self.p_m) else self.p_m + self.delta_p_m

    @property
    def actual_q_m(self) -> float:
        return self.q_m + self.delta_q_m

    @property
    def actual_theta_rad(self) -> float:
        return (self.theta_mrad + self.delta_theta_mrad) * 1e-3

    @property
    def incident_theta_rad(self) -> float:
        return (self.theta_mrad + self.delta_theta_mrad) * 1e-3

    @property
    def outgoing_theta_rad(self) -> float:
        return (self.theta_mrad - self.delta_theta_mrad) * 1e-3

    @property
    def has_misalignment(self) -> bool:
        return any(value != 0 for value in (self.delta_p_m, self.delta_q_m, self.delta_theta_mrad))


@dataclass(frozen=True)
class SimulationResult:
    coordinates_um: FloatArray
    ideal: FloatArray
    with_error: FloatArray
    ideal_fwhm_um: float
    error_fwhm_um: float
    ideal_rms_um: float
    error_rms_um: float
    ideal_gaussian_sigma_um: float
    ideal_gaussian_fwhm_um: float
    error_gaussian_sigma_um: float
    error_gaussian_fwhm_um: float
    effective_mirror_length_mm: float
    effective_divergence_urad: float
    method: str = "Ray mapping"
    expected_ideal_sigma_um: float = 0.0
    peak_intensity_ratio: float = 1.0
    normalization: str = "independent_peak"
    with_misalignment: FloatArray = None
    with_misalignment_and_error: FloatArray = None
    misalignment_fwhm_um: float = 0.0
    misalignment_error_fwhm_um: float = 0.0
    misalignment_rms_um: float = 0.0
    misalignment_error_rms_um: float = 0.0
    misalignment_gaussian_sigma_um: float = 0.0
    misalignment_gaussian_fwhm_um: float = 0.0
    misalignment_error_gaussian_sigma_um: float = 0.0
    misalignment_error_gaussian_fwhm_um: float = 0.0
    comparison_mode: str = "focus"
    ideal_captured_power: float = 1.0
    error_captured_power: float = 1.0
    misalignment_captured_power: float = 1.0
    misalignment_error_captured_power: float = 1.0
    actual_ray_count: int = 0
    actual_pupil_samples: int = 0
    actual_detector_samples: int = 0
    samples_per_fwhm: float = 0.0
    ideal_boundary_intensity_ratio: float = 0.0
    error_boundary_intensity_ratio: float = 0.0
    misalignment_boundary_intensity_ratio: float = 0.0
    misalignment_error_boundary_intensity_ratio: float = 0.0
    boundary_intensity_ratio: float = 0.0
    sampling_adequate: bool = True
    numerical_quality: str = "good"
    quality_warnings: Tuple[str, ...] = ()
    warning_text: str = ""

    @property
    def actual_sample_count(self) -> int:
        return self.actual_ray_count or self.actual_pupil_samples

    @property
    def warnings(self) -> Tuple[str, ...]:
        return self.quality_warnings


def _boundary_ratio(values: FloatArray) -> float:
    if values is None or values.size == 0:
        return 0.0
    peak = float(np.max(values))
    return float(max(values[0], values[-1]) / peak) if peak > 0 else 0.0


def _with_quality_diagnostics(
    result: SimulationResult,
    actual_ray_count: int = None,
    actual_pupil_samples: int = None,
) -> SimulationResult:
    ray_count = result.actual_ray_count if actual_ray_count is None else int(actual_ray_count)
    pupil_samples = result.actual_pupil_samples if actual_pupil_samples is None else int(actual_pupil_samples)
    detector_samples = int(result.coordinates_um.size)
    spacing = float(np.mean(np.diff(result.coordinates_um))) if detector_samples > 1 else np.inf
    widths = [value for value in (result.ideal_fwhm_um, result.error_fwhm_um) if value > 0]
    samples_per_fwhm = min(widths) / abs(spacing) if widths and spacing != 0 and np.isfinite(spacing) else 0.0
    boundary_ratios = (
        _boundary_ratio(result.ideal),
        _boundary_ratio(result.with_error),
        _boundary_ratio(result.with_misalignment),
        _boundary_ratio(result.with_misalignment_and_error),
    )
    warnings_list = []
    if ray_count and ray_count < max(10000, 20 * detector_samples):
        warnings_list.append(f"Sampling warning: only {ray_count:,} rays reached the detector; use at least {max(10000, 20 * detector_samples):,} for stable profiles.")
    if pupil_samples and pupil_samples < 512:
        warnings_list.append(f"Sampling warning: only {pupil_samples:,} pupil samples were used; use at least 512 to check convergence.")
    if 0 < samples_per_fwhm < 4:
        warnings_list.append(f"Sampling warning: the narrowest FWHM spans only {samples_per_fwhm:.1f} detector samples; use at least 4.")
    if max(boundary_ratios) > 1e-3:
        warnings_list.append(f"Boundary intensity warning: intensity at a detector boundary is {max(boundary_ratios):.3g} of peak; increase the detector range.")
    captured = (
        result.ideal_captured_power,
        result.error_captured_power,
        result.misalignment_captured_power,
        result.misalignment_error_captured_power,
    )
    minimum_captured = min(captured)
    if minimum_captured < 0.99:
        warnings_list.append(f"Captured-power warning: the detector contains as little as {minimum_captured:.1%} of a simulated profile; increase the detector range.")
    sampling_adequate = not any(message.startswith("Sampling warning") for message in warnings_list)
    return replace(
        result,
        actual_ray_count=ray_count,
        actual_pupil_samples=pupil_samples,
        actual_detector_samples=detector_samples,
        samples_per_fwhm=float(samples_per_fwhm),
        ideal_boundary_intensity_ratio=boundary_ratios[0],
        error_boundary_intensity_ratio=boundary_ratios[1],
        misalignment_boundary_intensity_ratio=boundary_ratios[2],
        misalignment_error_boundary_intensity_ratio=boundary_ratios[3],
        boundary_intensity_ratio=max(boundary_ratios),
        sampling_adequate=sampling_adequate,
        numerical_quality="good" if not warnings_list else "warning",
        quality_warnings=tuple(warnings_list),
        warning_text="\n".join(warnings_list),
    )


def save_simulation_result(result: SimulationResult, path) -> None:
    destination = Path(path)
    suffix = destination.suffix.lower()
    if suffix in (".h5", ".hdf5", ".hdf"):
        import h5py

        with h5py.File(destination, "w") as stream:
            stream["coordinates_um"] = result.coordinates_um
            stream["ideal_intensity"] = result.ideal
            stream["with_error_intensity"] = result.with_error
            if result.comparison_mode in ("misalignment", "full") and result.with_misalignment is not None:
                stream["with_misalignment_intensity"] = result.with_misalignment
            if result.comparison_mode == "full" and result.with_misalignment_and_error is not None:
                stream["with_misalignment_and_error_intensity"] = result.with_misalignment_and_error
            stream.attrs["method"] = result.method
            stream.attrs["coordinate_unit"] = "um"
            stream.attrs["intensity_normalization"] = result.normalization
            stream.attrs["peak_intensity_ratio"] = result.peak_intensity_ratio
            stream.attrs["ideal_captured_power"] = result.ideal_captured_power
            stream.attrs["error_captured_power"] = result.error_captured_power
        return
    if suffix not in (".csv", ".txt", ".dat"):
        raise ValueError("Simulation results can be saved as H5, HDF5, HDF, CSV, TXT, or DAT")
    delimiter = "," if suffix == ".csv" else "\t"
    columns = [result.coordinates_um, result.ideal, result.with_error]
    names = ["image_position_um", "ideal_intensity", "with_error_intensity"]
    if result.comparison_mode in ("misalignment", "full") and result.with_misalignment is not None:
        columns.append(result.with_misalignment)
        names.append("with_misalignment_intensity")
    if result.comparison_mode == "full" and result.with_misalignment_and_error is not None:
        columns.append(result.with_misalignment_and_error)
        names.append("with_misalignment_and_error_intensity")
    np.savetxt(destination, np.column_stack(columns), delimiter=delimiter, header=delimiter.join(names), comments="")


_LENGTH_TO_M = {
    "m": 1.0,
    "meter": 1.0,
    "metre": 1.0,
    "mm": 1e-3,
    "um": 1e-6,
    "µm": 1e-6,
    "μm": 1e-6,
    "nm": 1e-9,
    "a": 1e-10,
    "å": 1e-10,
    "angstrom": 1e-10,
}

_ANGLE_TO_RAD = {
    "rad": 1.0,
    "mrad": 1e-3,
    "urad": 1e-6,
    "µrad": 1e-6,
    "μrad": 1e-6,
    "nrad": 1e-9,
}


def _unit_factor(unit: str, factors: dict, quantity: str) -> float:
    normalized = unit.strip().lower()
    if normalized in factors:
        return factors[normalized]
    if not normalized:
        raise ValueError(f"Set the profile {quantity} unit before simulation")
    raise ValueError(f"Unsupported {quantity} unit: {unit}")


def _profile_slopes(profile: Profile, input_kind: str) -> Tuple[FloatArray, FloatArray]:
    coordinates_m, _, slopes = _profile_errors(profile, input_kind)
    return coordinates_m, slopes


def _profile_errors(profile: Profile, input_kind: str) -> Tuple[FloatArray, FloatArray, FloatArray]:
    coordinate_factor = _unit_factor(profile.coordinate_unit, _LENGTH_TO_M, "coordinate")
    coordinates_m = profile.coordinates * coordinate_factor
    if input_kind == "height":
        height_factor = _unit_factor(profile.value_unit, _LENGTH_TO_M, "height")
        heights_m = profile.values * height_factor
        slopes = np.gradient(heights_m, coordinates_m, edge_order=2 if heights_m.size >= 3 else 1)
    else:
        slope_factor = _unit_factor(profile.value_unit, _ANGLE_TO_RAD, "slope")
        slopes = profile.values * slope_factor
        heights_m = cumulative_trapezoid(slopes, coordinates_m, initial=0.0)
        heights_m -= np.mean(heights_m)
    return coordinates_m, heights_m, slopes


def _fwhm(coordinates: FloatArray, values: FloatArray) -> float:
    if values.size < 2 or np.max(values) <= 0:
        return 0.0
    above = np.flatnonzero(values >= np.max(values) / 2.0)
    if above.size < 2:
        return float(np.mean(np.diff(coordinates)))
    return float(coordinates[above[-1]] - coordinates[above[0]])


def _rms_width(coordinates: FloatArray, values: FloatArray) -> float:
    total = np.sum(values)
    if total <= 0:
        return 0.0
    centroid = np.sum(coordinates * values) / total
    return float(np.sqrt(np.sum(values * (coordinates - centroid) ** 2) / total))


def _gaussian_fit_size(coordinates: FloatArray, values: FloatArray) -> Tuple[float, float]:
    positive = values > np.max(values) * 1e-6
    x = coordinates[positive]
    y = values[positive]
    if x.size < 3:
        return 0.0, 0.0
    centroid = float(np.sum(x * y) / np.sum(y))
    sigma = _rms_width(x, y)
    if sigma <= 0:
        return 0.0, 0.0

    def gaussian(position, amplitude, center, width):
        return amplitude * np.exp(-0.5 * ((position - center) / width) ** 2)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            fitted, _ = curve_fit(
                gaussian,
                x,
                y,
                p0=(float(np.max(y)), centroid, sigma),
                bounds=([0.0, float(np.min(x)), np.finfo(float).eps], [np.inf, float(np.max(x)), np.inf]),
                maxfev=20000,
            )
        fitted_sigma = abs(float(fitted[2]))
    except (RuntimeError, ValueError):
        fitted_sigma = sigma
    return fitted_sigma, 2.0 * np.sqrt(2.0 * np.log(2.0)) * fitted_sigma


def _normalized_histogram(values: FloatArray, edges: FloatArray) -> FloatArray:
    counts, _ = np.histogram(values, bins=edges)
    widths = np.diff(edges)
    density = counts.astype(float) / widths
    area = np.sum(density * widths)
    if area <= 0:
        raise ValueError("Ray mapping produced an empty detector profile")
    return density / area


def _conic_coefficients(p_m: float, q_m: float, grazing_rad: float) -> Tuple[float, float, float, float]:
    h = (p_m - q_m) * np.cos(grazing_rad)
    return h * h + 4.0 * p_m * q_m, h, np.sin(grazing_rad), np.cos(grazing_rad)


def exact_conic_sag_slope(longitudinal: FloatArray, p_m: float, q_m: float, grazing_rad: float) -> Tuple[FloatArray, FloatArray]:
    y = np.asarray(longitudinal, dtype=float)
    sine = np.sin(grazing_rad)
    cosine = np.cos(grazing_rad)
    if np.isposinf(p_m):
        radicand = 1.0 - y * cosine / q_m
        if np.any(radicand <= 0.0):
            raise ValueError("Longitudinal coordinates lie outside the physical conic domain")
        root = np.sqrt(radicand)
        sag = sine * y * y / (q_m * (1.0 + root) ** 2)
        slope = sine * y / (q_m * root * (1.0 + root))
        return sag, slope
    coefficient, h, _, _ = _conic_coefficients(p_m, q_m, grazing_rad)
    b = 2.0 * sine * (p_m + q_m) * (h * y - 2.0 * p_m * q_m)
    c = (p_m + q_m) ** 2 * sine**2 * y**2
    discriminant = b * b - 4.0 * coefficient * c
    tolerance = 64.0 * np.finfo(float).eps * np.maximum(b * b + np.abs(4.0 * coefficient * c), 1.0)
    if np.any(discriminant < -tolerance):
        raise ValueError("Longitudinal coordinates lie outside the physical conic domain")
    discriminant = np.maximum(discriminant, 0.0)
    q_root = -0.5 * (b + np.where(b >= 0, 1.0, -1.0) * np.sqrt(discriminant))
    sag = np.divide(c, q_root, out=np.zeros_like(c), where=q_root != 0)
    slope_radicand = 1.0 - (h * y + y * y) / (p_m * q_m)
    if np.any(slope_radicand <= 0.0):
        raise ValueError("Longitudinal coordinates lie outside the physical conic domain")
    denominator = np.sqrt(slope_radicand)
    slope = (p_m + q_m) * sine / coefficient * ((h + 2.0 * y) / denominator - h)
    return sag, slope


@dataclass(frozen=True)
class EllipseFitResult:
    p_m: float
    q_m: float
    theta_mrad: float
    xc_m: float
    offset_si: float
    tilt_rad: float
    range_min: float
    range_max: float
    fitted_profile: Profile
    residual_profile: Profile
    residual_rms: float
    residual_pv: float
    sample_count: int
    fixed_p: bool
    fixed_q: bool
    fixed_theta: bool
    success: bool
    message: str
    evaluations: int
    parameter_count: int = 0
    degrees_of_freedom: int = 0
    condition_number: float = 0.0


def ellipse_height_model(
    coordinates_m: FloatArray,
    xc_m: float,
    offset_m: float,
    tilt_rad: float,
    p_m: float,
    q_m: float,
    theta_rad: float,
) -> FloatArray:
    u = np.asarray(coordinates_m, dtype=float) - xc_m
    radicand = p_m * q_m * (
        p_m * q_m
        - 2.0 * u**2
        + p_m * q_m * np.cos(2.0 * tilt_rad)
        + 2.0 * q_m * u * np.cos(tilt_rad - theta_rad)
        - 2.0 * p_m * u * np.cos(tilt_rad + theta_rad)
    )
    root = np.sqrt(np.maximum(radicand, 0.0))
    denominator = (
        p_m**2
        + 4.0 * p_m * q_m
        + q_m**2
        + q_m
        * (
            2.0 * p_m * np.cos(2.0 * tilt_rad)
            + q_m * np.cos(2.0 * tilt_rad - 2.0 * theta_rad)
            - 2.0 * p_m * np.cos(2.0 * theta_rad)
        )
        + p_m**2 * np.cos(2.0 * tilt_rad + 2.0 * theta_rad)
    )
    numerator = (
        -u * (2.0 * p_m * q_m + (p_m**2 + q_m**2) * np.cos(2.0 * theta_rad)) * np.sin(2.0 * tilt_rad)
        + (p_m + q_m)
        * (
            4.0 * p_m * q_m * np.cos(tilt_rad) * np.sin(theta_rad)
            - 2.0 * np.sqrt(2.0) * root * np.sin(theta_rad)
            + (q_m - p_m) * u * np.cos(2.0 * tilt_rad) * np.sin(2.0 * theta_rad)
        )
    )
    return offset_m + numerator / denominator


def ellipse_slope_model(
    coordinates_m: FloatArray,
    xc_m: float,
    offset_rad: float,
    p_m: float,
    q_m: float,
    theta_rad: float,
) -> FloatArray:
    _, slope = exact_conic_sag_slope(np.asarray(coordinates_m, dtype=float) - xc_m, p_m, q_m, theta_rad)
    return slope + offset_rad


def fit_ellipse_profile(
    profile: Profile,
    p_m: float,
    q_m: float,
    theta_mrad: float,
    fix_p: bool,
    fix_q: bool,
    fix_theta: bool,
    range_min: float,
    range_max: float,
    xc_limit_mm: float = 2.0,
) -> EllipseFitResult:
    if profile.kind not in ("height", "slope"):
        raise ValueError("Ellipse fitting requires a profile tagged as height or slope")
    if not all(np.isfinite(value) for value in (p_m, q_m, theta_mrad, range_min, range_max, xc_limit_mm)):
        raise ValueError("Ellipse fit inputs must be finite")
    if p_m <= 0 or q_m <= 0 or theta_mrad <= 0:
        raise ValueError("p, q, and theta must be positive")
    if range_min >= range_max:
        raise ValueError("Fit range start must be smaller than its end")
    if xc_limit_mm <= 0:
        raise ValueError("xc limit must be positive")
    coordinate_factor = _unit_factor(profile.coordinate_unit, _LENGTH_TO_M, "coordinate")
    x_all = profile.coordinates * coordinate_factor
    mask = (profile.coordinates >= range_min) & (profile.coordinates <= range_max)
    minimum_count = 3 if profile.kind == "height" else 2
    if np.count_nonzero(mask) < minimum_count:
        raise ValueError(f"Ellipse fit range must contain at least {minimum_count} samples")
    x = x_all[mask]
    x_reference = 0.5 * (float(np.min(x)) + float(np.max(x)))
    x_local = x - x_reference
    x_all_local = x_all - x_reference
    xc_limit = xc_limit_mm * 1e-3
    theta_rad = theta_mrad * 1e-3
    value_factor = _unit_factor(
        profile.value_unit,
        _LENGTH_TO_M if profile.kind == "height" else _ANGLE_TO_RAD,
        profile.kind,
    )
    observed_all = profile.values * value_factor
    observed = observed_all[mask]
    if profile.kind == "height":
        base_names = ["xc", "offset", "tilt"]
        initial = [0.0, float(np.min(observed)), 0.0]
        lower = [-xc_limit, -1e10, -1e-3]
        upper = [xc_limit, 1e10, 1e-3]
    else:
        base_names = ["xc", "offset"]
        initial = [0.0, float(np.mean(observed))]
        lower = [-xc_limit, -1e10]
        upper = [xc_limit, 1e10]
    names = list(base_names)
    if not fix_p:
        if not 0.1 <= p_m <= 100.0:
            raise ValueError("Free p initial value must be between 0.1 and 100 m")
        names.append("p")
        initial.append(p_m)
        lower.append(0.1)
        upper.append(100.0)
    if not fix_q:
        if not 0.01 <= q_m <= 100.0:
            raise ValueError("Free q initial value must be between 0.01 and 100 m")
        names.append("q")
        initial.append(q_m)
        lower.append(0.01)
        upper.append(100.0)
    if not fix_theta:
        if not 0.0 < theta_rad <= 0.010:
            raise ValueError("Free theta initial value must be between 0 and 10 mrad")
        names.append("theta")
        initial.append(theta_rad)
        lower.append(0.0)
        upper.append(0.010)
    if x.size <= len(names):
        raise ValueError(f"Ellipse fit requires more samples than free parameters ({len(names)})")

    def unpack(values):
        parameters = dict(zip(names, values))
        return (
            parameters["xc"],
            parameters["offset"],
            parameters.get("tilt", 0.0),
            parameters.get("p", p_m),
            parameters.get("q", q_m),
            parameters.get("theta", theta_rad),
        )

    def objective(values):
        xc, offset, tilt, p_value, q_value, theta_value = unpack(values)
        if profile.kind == "height":
            model = ellipse_height_model(x_local, xc, offset, tilt, p_value, q_value, theta_value)
        else:
            model = ellipse_slope_model(x_local, xc, offset, p_value, q_value, theta_value)
        if not np.all(np.isfinite(model)):
            return 1e100
        return float(np.sum(np.abs(model - observed)))

    starts = [np.asarray(initial, dtype=float)]
    for fraction in (-0.5, 0.5):
        candidate = np.asarray(initial, dtype=float)
        candidate[0] = fraction * xc_limit
        starts.append(candidate)
    optimizations = [
        minimize(
            objective,
            start,
            method="Nelder-Mead",
            bounds=list(zip(lower, upper)),
            options={
                "xatol": 1e-10 if profile.kind == "height" else 1e-9,
                "maxiter": 20000,
                "maxfev": 20000,
            },
        )
        for start in starts
    ]
    successful = [result for result in optimizations if result.success and np.all(np.isfinite(result.x))]
    if not successful:
        best = min(optimizations, key=lambda result: float(result.fun) if np.isfinite(result.fun) else np.inf)
        raise ValueError(f"Ellipse fit did not converge: {best.message}")
    interior = [result for result in successful if abs(result.x[0]) < 0.999 * xc_limit]
    if not interior:
        raise ValueError(f"Ellipse fit reached the xc boundary (±{xc_limit_mm:g} mm); increase the xc limit only if physically justified")
    optimization = min(interior, key=lambda result: float(result.fun))
    xc, offset, tilt, fitted_p, fitted_q, fitted_theta = unpack(optimization.x)
    if profile.kind == "height":
        fitted_si = ellipse_height_model(x_all_local, xc, offset, tilt, fitted_p, fitted_q, fitted_theta)
    else:
        fitted_si = ellipse_slope_model(x_all_local, xc, offset, fitted_p, fitted_q, fitted_theta)
    fitted_values = fitted_si / value_factor
    residual_values = profile.values - fitted_values
    fitted_profile = Profile(profile.coordinates.copy(), fitted_values, f"{profile.name}_ellipse_fit", profile.coordinate_unit, profile.value_unit, profile.kind)
    residual_profile = Profile(profile.coordinates.copy(), residual_values, f"{profile.name}_ellipse_residual", profile.coordinate_unit, profile.value_unit, profile.kind)
    residual_in_range = residual_values[mask]
    steps = np.maximum(np.abs(optimization.x) * 1e-6, 1e-10)
    jacobian = np.empty((x.size, len(names)))
    for column, step in enumerate(steps):
        plus = optimization.x.copy()
        minus = optimization.x.copy()
        plus[column] += step
        minus[column] -= step
        p_plus = unpack(plus)
        p_minus = unpack(minus)
        if profile.kind == "height":
            model_plus = ellipse_height_model(x_local, *p_plus)
            model_minus = ellipse_height_model(x_local, *p_minus)
        else:
            model_plus = ellipse_slope_model(x_local, p_plus[0], p_plus[1], p_plus[3], p_plus[4], p_plus[5])
            model_minus = ellipse_slope_model(x_local, p_minus[0], p_minus[1], p_minus[3], p_minus[4], p_minus[5])
        jacobian[:, column] = (model_plus - model_minus) / (2.0 * step)
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    condition_number = float(np.inf if singular_values[-1] <= np.finfo(float).eps * singular_values[0] else singular_values[0] / singular_values[-1])
    return EllipseFitResult(
        fitted_p,
        fitted_q,
        fitted_theta * 1e3,
        xc + x_reference,
        offset,
        tilt,
        range_min,
        range_max,
        fitted_profile,
        residual_profile,
        float(np.sqrt(np.mean(residual_in_range**2))),
        float(np.ptp(residual_in_range)),
        int(np.count_nonzero(mask)),
        fix_p,
        fix_q,
        fix_theta,
        bool(optimization.success),
        str(optimization.message),
        int(optimization.nfev),
        len(names),
        int(x.size - len(names)),
        condition_number,
    )


def _trace_exact_conic(
    source_offsets: FloatArray,
    divergence: FloatArray,
    p_m: float,
    q_m: float,
    grazing_rad: float,
    error_coordinates: FloatArray,
    error_slopes: FloatArray,
    aperture_min: float,
    aperture_max: float,
    placement_p_m: float = None,
    placement_q_m: float = None,
    placement_grazing_rad: float = None,
    placement_outgoing_rad: float = None,
    detector_offset_m: float = 0.0,
) -> Tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    actual_p = p_m if placement_p_m is None else placement_p_m
    actual_q = q_m if placement_q_m is None else placement_q_m
    actual_grazing = grazing_rad if placement_grazing_rad is None else placement_grazing_rad
    actual_outgoing = actual_grazing if placement_outgoing_rad is None else placement_outgoing_rad
    incident_cosine = np.cos(actual_grazing)
    incident_sine = np.sin(actual_grazing)
    outgoing_cosine = np.cos(actual_outgoing)
    outgoing_sine = np.sin(actual_outgoing)
    nominal_source = np.array([-actual_p * incident_cosine, actual_p * incident_sine]) if np.isfinite(actual_p) else None
    nominal_focus = np.array([(actual_q + detector_offset_m) * outgoing_cosine, (actual_q + detector_offset_m) * outgoing_sine])
    incident_axis = np.array([incident_cosine, -incident_sine])
    outgoing_axis = np.array([outgoing_cosine, outgoing_sine])
    source_transverse = np.array([incident_sine, incident_cosine])
    detector_transverse = np.array([-outgoing_sine, outgoing_cosine])
    if np.isfinite(p_m):
        source_points = nominal_source + source_offsets[:, None] * source_transverse
    else:
        target_sag, _ = exact_conic_sag_slope(source_offsets, p_m, q_m, grazing_rad)
        target_points = np.column_stack((source_offsets, target_sag))
        source_points = target_points - actual_q * incident_axis
    angles = np.arctan2(incident_axis[1], incident_axis[0]) + divergence
    directions = np.column_stack((np.cos(angles), np.sin(angles)))

    roots = np.divide(-source_points[:, 1], directions[:, 1], out=np.full(source_offsets.size, actual_q), where=np.abs(directions[:, 1]) > np.finfo(float).eps)
    roots = np.maximum(roots, 0.0)
    for _ in range(12):
        points = source_points + roots[:, None] * directions
        sag, design_slope = exact_conic_sag_slope(points[:, 0], p_m, q_m, grazing_rad)
        difference = points[:, 1] - sag
        derivative = directions[:, 1] - design_slope * directions[:, 0]
        roots -= np.divide(difference, derivative, out=np.zeros_like(difference), where=np.abs(derivative) > np.finfo(float).eps)
    points = source_points + roots[:, None] * directions
    sag_check, _ = exact_conic_sag_slope(points[:, 0], p_m, q_m, grazing_rad)
    residual = np.abs(points[:, 1] - sag_check)
    scale = np.maximum(1.0, np.abs(points[:, 1]))
    valid = np.isfinite(points).all(axis=1) & (roots > 0) & (residual <= 1e-10 * scale)
    points = points[valid]
    directions = directions[valid]
    meridional = points[:, 0]
    aperture = (meridional >= aperture_min) & (meridional <= aperture_max)
    points = points[aperture]
    directions = directions[aperture]
    meridional = meridional[aperture]
    if points.shape[0] < 100:
        raise ValueError("Source divergence sends too few rays onto the loaded mirror aperture")

    _, design_slopes = exact_conic_sag_slope(meridional, p_m, q_m, grazing_rad)
    normal = np.column_stack((-design_slopes, np.ones_like(design_slopes)))
    normal /= np.linalg.norm(normal, axis=1)[:, None]

    def reflected_directions(normals: FloatArray) -> FloatArray:
        return directions - 2.0 * np.sum(directions * normals, axis=1)[:, None] * normals

    def detector_positions(reflected: FloatArray) -> FloatArray:
        denominator = reflected @ outgoing_axis
        distance = ((nominal_focus - points) @ outgoing_axis) / denominator
        detector_points = points + distance[:, None] * reflected
        return (detector_points - nominal_focus) @ detector_transverse

    ideal_reflected = reflected_directions(normal)
    ideal_positions = detector_positions(ideal_reflected)
    pupil_distance = -(points @ outgoing_axis) / (ideal_reflected @ outgoing_axis)
    pupil_points = points + pupil_distance[:, None] * ideal_reflected
    pupil_coordinates = pupil_points @ detector_transverse
    slope_errors = np.interp(meridional, error_coordinates, error_slopes)
    normal_angles = np.arctan2(normal[:, 1], normal[:, 0]) + slope_errors
    error_normals = np.column_stack((np.cos(normal_angles), np.sin(normal_angles)))
    return ideal_positions, detector_positions(reflected_directions(error_normals)), pupil_coordinates, meridional


def _prepare_rays(profile: Profile, parameters: RayMappingParameters):
    if profile.kind == "psd":
        raise ValueError("Simulation requires a height-error or slope-error profile, not a PSD")
    coordinates_m, slopes = _profile_slopes(profile, parameters.input_kind)
    coordinates_m = coordinates_m - (coordinates_m[0] + coordinates_m[-1]) / 2.0
    profile_length_m = coordinates_m[-1] - coordinates_m[0]
    requested_length_m = parameters.mirror_length_mm * 1e-3
    effective_length_m = min(requested_length_m, profile_length_m) if requested_length_m > 0 else profile_length_m
    aperture_min = -effective_length_m / 2.0
    aperture_max = effective_length_m / 2.0
    grazing_rad = parameters.actual_theta_rad
    acceptance_rad = effective_length_m * np.sin(grazing_rad) / parameters.actual_p_m if np.isfinite(parameters.actual_p_m) else 0.0
    rng = np.random.default_rng(parameters.random_seed)
    if np.isposinf(parameters.actual_p_m):
        source_position = rng.uniform(aperture_min, aperture_max, parameters.ray_count)
    elif parameters.source_size_kind == "gaussian" and parameters.source_sigma_um > 0:
        source_position = rng.normal(0.0, parameters.source_sigma_um * 1e-6, parameters.ray_count)
    else:
        source_position = np.zeros(parameters.ray_count)
    divergence_width = parameters.divergence_width_urad * 1e-6
    if divergence_width == 0 and np.isfinite(parameters.p_m):
        divergence_width = acceptance_rad
        divergence_kind = "uniform"
    else:
        divergence_kind = parameters.divergence_kind
    if divergence_kind == "gaussian" and divergence_width > 0:
        divergence = rng.normal(0.0, divergence_width, parameters.ray_count)
    elif divergence_width > 0:
        divergence = rng.uniform(-divergence_width / 2.0, divergence_width / 2.0, parameters.ray_count)
    else:
        divergence = np.zeros(parameters.ray_count)
    return coordinates_m, slopes, effective_length_m, grazing_rad, divergence_width, source_position, divergence, aperture_min, aperture_max


def ray_mapping(profile: Profile, parameters: RayMappingParameters) -> SimulationResult:
    coordinates_m, slopes, effective_length_m, grazing_rad, divergence_width, source_position, divergence, aperture_min, aperture_max = _prepare_rays(profile, parameters)
    mirror_positions = (source_position + parameters.actual_p_m * divergence) / np.sin(grazing_rad)
    mirror_positions += (coordinates_m[0] + coordinates_m[-1]) / 2.0
    accepted = (mirror_positions >= aperture_min) & (mirror_positions <= aperture_max)
    if np.count_nonzero(accepted) < 100:
        raise ValueError("Source divergence sends too few rays onto the loaded mirror aperture")
    source_position = source_position[accepted]
    mirror_positions = mirror_positions[accepted]
    sampled_slopes = np.interp(mirror_positions, coordinates_m, slopes)
    design_sag, design_slope = exact_conic_sag_slope(mirror_positions, parameters.p_m, parameters.q_m, parameters.theta_mrad * 1e-3)
    points = np.column_stack((mirror_positions, design_sag))
    focus = np.array([parameters.actual_q_m * np.cos(parameters.outgoing_theta_rad), parameters.actual_q_m * np.sin(parameters.outgoing_theta_rad)])
    if np.isfinite(parameters.actual_p_m):
        source = np.array([-parameters.actual_p_m * np.cos(parameters.incident_theta_rad), parameters.actual_p_m * np.sin(parameters.incident_theta_rad)])
        incident = points - source
        incident /= np.linalg.norm(incident, axis=1)[:, None]
    else:
        incident = np.repeat(np.array([[np.cos(parameters.incident_theta_rad), -np.sin(parameters.incident_theta_rad)]]), points.shape[0], axis=0)
    outgoing = focus - points
    outgoing /= np.linalg.norm(outgoing, axis=1)[:, None]
    required_normal = incident - outgoing
    required_normal /= np.linalg.norm(required_normal, axis=1)[:, None]
    required_normal[required_normal[:, 1] < 0] *= -1
    design_normal_angle = np.arctan2(np.ones_like(design_slope), -design_slope)
    required_normal_angle = np.arctan2(required_normal[:, 1], required_normal[:, 0])
    placement_error = design_normal_angle - required_normal_angle
    detector_distance = parameters.actual_q_m + parameters.detector_offset_um * 1e-6
    if detector_distance <= 0:
        raise ValueError("Detector offset must leave a positive propagation distance")
    sigma_image_m = detector_distance / parameters.actual_p_m * parameters.source_sigma_um * 1e-6 if parameters.source_size_kind == "gaussian" and np.isfinite(parameters.actual_p_m) else 0.0
    ideal_positions = 2.0 * detector_distance * placement_error
    error_positions = 2.0 * detector_distance * (placement_error + sampled_slopes)
    spread = max(np.quantile(np.abs(error_positions), 0.999), 5.0 * sigma_image_m, 1e-9)
    detector_bins = parameters.detector_bins
    if sigma_image_m > 0:
        detector_bins = max(detector_bins, int(np.ceil(2.2 * spread / (sigma_image_m / 12.0))))
        detector_bins = min(detector_bins, 20001)
        if detector_bins % 2 == 0:
            detector_bins += 1
    edges = np.linspace(-1.1 * spread, 1.1 * spread, detector_bins + 1)
    centers_m = (edges[:-1] + edges[1:]) / 2.0
    bin_width = edges[1] - edges[0]
    if sigma_image_m > 0:
        if np.allclose(ideal_positions, 0.0, rtol=0.0, atol=np.finfo(float).eps):
            ideal = np.exp(-0.5 * (centers_m / sigma_image_m) ** 2)
        else:
            ideal = gaussian_filter1d(_normalized_histogram(ideal_positions, edges), sigma_image_m / bin_width, mode="constant", truncate=5.0)
        error = ideal.copy() if np.allclose(error_positions, ideal_positions, rtol=0.0, atol=np.finfo(float).eps) else gaussian_filter1d(_normalized_histogram(error_positions, edges), sigma_image_m / bin_width, mode="constant", truncate=5.0)
    else:
        ideal = np.zeros(detector_bins)
        ideal = _normalized_histogram(ideal_positions, edges)
        error = _normalized_histogram(error_positions, edges)
    ideal_area = trapezoid(ideal, centers_m)
    error_area = trapezoid(error, centers_m)
    if ideal_area > 0:
        ideal /= ideal_area
    if error_area > 0:
        error /= error_area
    peak_ratio = float(np.max(error) / np.max(ideal))
    ideal /= np.max(ideal)
    error /= np.max(error)
    coordinates_um = centers_m * 1e6
    ideal_gaussian_sigma = _gaussian_fit_size(coordinates_um, ideal)[0]
    ideal_gaussian_fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0)) * ideal_gaussian_sigma
    error_gaussian_sigma, error_gaussian_fwhm = _gaussian_fit_size(coordinates_um, error)
    result = SimulationResult(
        coordinates_um,
        ideal,
        error,
        ideal_gaussian_fwhm,
        _fwhm(coordinates_um, error),
        ideal_gaussian_sigma,
        _rms_width(coordinates_um, error),
        ideal_gaussian_sigma,
        ideal_gaussian_fwhm,
        error_gaussian_sigma,
        error_gaussian_fwhm,
        effective_length_m * 1e3,
        divergence_width * 1e6,
        "Ray mapping",
        ideal_gaussian_sigma,
        peak_ratio,
    )
    return _with_quality_diagnostics(result, actual_ray_count=mirror_positions.size)


def ray_tracing(profile: Profile, parameters: RayMappingParameters) -> SimulationResult:
    coordinates_m, slopes, effective_length_m, grazing_rad, divergence_width, source_position, divergence, aperture_min, aperture_max = _prepare_rays(profile, parameters)

    ideal_positions, error_positions, _, _ = _trace_exact_conic(
        source_position,
        divergence,
        parameters.p_m,
        parameters.q_m,
        parameters.theta_mrad * 1e-3,
        coordinates_m,
        slopes,
        aperture_min,
        aperture_max,
        parameters.actual_p_m,
        parameters.actual_q_m,
        parameters.incident_theta_rad,
        parameters.outgoing_theta_rad,
        parameters.detector_offset_um * 1e-6,
    )
    expected_sigma_m = parameters.actual_q_m / parameters.actual_p_m * parameters.source_sigma_um * 1e-6 if parameters.source_size_kind == "gaussian" and np.isfinite(parameters.actual_p_m) else 0.0
    return _profiles_from_rays(ideal_positions, error_positions, effective_length_m, divergence_width, slopes, parameters.detector_bins, parameters.actual_q_m, "Ray tracing", expected_sigma_m, parameters.detector_half_range_um)


def photon_wavelength_m(energy_kev: float) -> float:
    if energy_kev <= 0:
        raise ValueError("Photon energy must be positive")
    return 1.239841984e-9 / energy_kev


def _fresnel_focus_kernel(
    pupil_coordinates: FloatArray,
    amplitude: FloatArray,
    phase_error: FloatArray,
    wavelength_m: float,
    distance_m: float,
    sample_count: int,
) -> Tuple[FloatArray, FloatArray]:
    low, high = float(np.min(pupil_coordinates)), float(np.max(pupil_coordinates))
    count = max(128, int(sample_count))
    pupil = np.linspace(low, high, count)
    density = np.interp(pupil, pupil_coordinates, amplitude, left=0.0, right=0.0)
    phase = np.interp(pupil, pupil_coordinates, phase_error, left=0.0, right=0.0)
    spherical_phase = np.exp(-1j * np.pi * pupil**2 / (wavelength_m * distance_m))
    field = np.sqrt(np.maximum(density, 0.0)) * spherical_phase * np.exp(1j * phase)
    focal_integrand = field * np.conj(spherical_phase)
    padding = 8
    padded = count * padding
    du = pupil[1] - pupil[0]
    spectrum = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(focal_integrand), n=padded))
    frequencies = np.fft.fftshift(np.fft.fftfreq(padded, du))
    coordinates = wavelength_m * distance_m * frequencies
    intensity = np.abs(spectrum) ** 2
    area = trapezoid(intensity, coordinates)
    if area <= 0:
        raise ValueError("Hybrid pupil propagation produced zero intensity")
    return coordinates, intensity / area


def _shadow_near_field_kernel(
    pupil_rays: FloatArray,
    mirror_rays: FloatArray,
    incidence_rays: FloatArray,
    profile_coordinates: FloatArray,
    profile_heights: FloatArray,
    wavelength_m: float,
    focal_length_m: float,
    pupil_samples: int,
    phase_enabled: bool,
) -> Tuple[FloatArray, FloatArray]:
    order = np.argsort(pupil_rays)
    pupil_rays = pupil_rays[order]
    mirror_rays = mirror_rays[order]
    incidence_rays = incidence_rays[order]
    bins = min(200, max(10, pupil_rays.size // 20))
    edges = np.linspace(pupil_rays[0], pupil_rays[-1], bins + 1)
    counts, _ = np.histogram(pupil_rays, edges)
    centers = (edges[:-1] + edges[1:]) / 2.0
    width = centers[-1] - centers[0]
    fft_size = int(min(100.0 * width**2 / (0.88 * wavelength_m * abs(focal_length_m)), max(128, pupil_samples)))
    fft_size = max(128, fft_size)
    pupil = np.linspace(centers[0], centers[-1], fft_size)
    illumination = np.interp(pupil, centers, counts.astype(float), left=0.0, right=0.0)
    field = np.sqrt(np.maximum(illumination, 0.0)).astype(complex)
    k = 2.0 * np.pi / wavelength_m
    field *= np.exp(-1j * k * pupil**2 / (2.0 * focal_length_m))
    if phase_enabled:
        fit_degree_position = min(6, pupil_rays.size - 1)
        fit_degree_angle = min(3, pupil_rays.size - 1)
        position_map = np.poly1d(np.polyfit(pupil_rays, mirror_rays, fit_degree_position))
        angle_map = np.poly1d(np.polyfit(pupil_rays, incidence_rays, fit_degree_angle))
        height = np.interp(position_map(pupil), profile_coordinates, profile_heights, left=0.0, right=0.0)
        field *= np.exp(-4j * np.pi / wavelength_m * np.sin(angle_map(pupil)) * height)
    spacing = pupil[1] - pupil[0]
    frequencies = np.fft.fftfreq(fft_size, spacing)
    propagated = np.fft.ifft(np.fft.fft(field) * np.exp(-1j * np.pi * wavelength_m * focal_length_m * frequencies**2))
    intensity = np.abs(propagated) ** 2
    slope = np.gradient(profile_heights, profile_coordinates, edge_order=2 if profile_heights.size >= 3 else 1)
    crop = max(40.0 * 0.88 * wavelength_m * abs(focal_length_m) / width, 16.0 * float(np.sqrt(np.mean(slope**2))) * abs(focal_length_m))
    keep = np.abs(pupil) <= crop / 2.0
    coordinates = pupil[keep]
    intensity = intensity[keep]
    area = trapezoid(intensity, coordinates)
    if area <= 0:
        raise ValueError("Hybrid near-field propagation produced zero intensity")
    return coordinates, intensity / area


def hybrid(profile: Profile, parameters: RayMappingParameters) -> SimulationResult:
    coordinates_m, heights_m, slopes = _profile_errors(profile, parameters.input_kind)
    center = (coordinates_m[0] + coordinates_m[-1]) / 2.0
    coordinates_m = coordinates_m - center
    profile_length = coordinates_m[-1] - coordinates_m[0]
    requested = parameters.mirror_length_mm * 1e-3
    effective_length = min(requested, profile_length) if requested > 0 else profile_length
    aperture_min, aperture_max = -effective_length / 2.0, effective_length / 2.0
    design_grazing = parameters.theta_mrad * 1e-3
    grazing = parameters.actual_theta_rad
    prepared = _prepare_rays(profile, parameters)
    _, _, _, _, divergence_width, source_positions, divergence, _, _ = prepared
    ideal_positions, _, pupil_rays, mirror_rays = _trace_exact_conic(
        source_positions,
        divergence,
        parameters.p_m,
        parameters.q_m,
        design_grazing,
        coordinates_m,
        np.zeros_like(slopes),
        aperture_min,
        aperture_max,
        parameters.actual_p_m,
        parameters.actual_q_m,
        parameters.incident_theta_rad,
        parameters.outgoing_theta_rad,
    )
    _, design_slopes = exact_conic_sag_slope(mirror_rays, parameters.p_m, parameters.q_m, design_grazing)
    normal = np.column_stack((-design_slopes, np.ones_like(design_slopes)))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    cosine, sine = np.cos(grazing), np.sin(grazing)
    if np.isfinite(parameters.actual_p_m):
        source = np.array([-parameters.actual_p_m * cosine, parameters.actual_p_m * sine])
        sag, _ = exact_conic_sag_slope(mirror_rays, parameters.p_m, parameters.q_m, design_grazing)
        points = np.column_stack((mirror_rays, sag))
        incident = points - source
        incident /= np.linalg.norm(incident, axis=1)[:, None]
    else:
        incident = np.repeat(np.array([[cosine, -sine]]), mirror_rays.size, axis=0)
    incidence_rays = np.arcsin(np.clip(np.abs(np.sum(incident * normal, axis=1)), 0.0, 1.0))
    wavelength = photon_wavelength_m(parameters.photon_energy_kev)
    propagation_distance = parameters.actual_q_m + parameters.detector_offset_um * 1e-6
    if propagation_distance <= 0:
        raise ValueError("Detector offset must leave a positive propagation distance")
    kernel_x, ideal_kernel = _shadow_near_field_kernel(pupil_rays, mirror_rays, incidence_rays, coordinates_m, heights_m, wavelength, propagation_distance, parameters.hybrid_fft_samples, False)
    _, error_kernel = _shadow_near_field_kernel(pupil_rays, mirror_rays, incidence_rays, coordinates_m, heights_m, wavelength, propagation_distance, parameters.hybrid_fft_samples, True)
    ray_low, ray_high = np.quantile(ideal_positions, (0.001, 0.999))
    kernel_limit = max(abs(kernel_x[np.flatnonzero(ideal_kernel > np.max(ideal_kernel) * 1e-6)]))
    automatic_extent = max(abs(ray_low), abs(ray_high)) + kernel_limit
    extent = parameters.detector_half_range_um * 1e-6 or automatic_extent
    if extent <= 0:
        raise ValueError("Hybrid detector half-range must be positive")
    dx = min(np.mean(np.diff(kernel_x)), max(extent * 2 / 20000, 1e-12))
    count = min(20001, max(parameters.detector_bins, int(np.ceil(2 * extent / dx))))
    if count % 2 == 0:
        count += 1
    target = np.linspace(-extent, extent, count)
    ray_edges = np.linspace(-extent - (target[1] - target[0]) / 2, extent + (target[1] - target[0]) / 2, count + 1)
    ray_pdf = _normalized_histogram(ideal_positions, ray_edges)
    ideal_kernel_grid = np.interp(target, kernel_x, ideal_kernel, left=0.0, right=0.0)
    error_kernel_grid = np.interp(target, kernel_x, error_kernel, left=0.0, right=0.0)
    spacing = target[1] - target[0]
    ideal = fftconvolve(ray_pdf, ideal_kernel_grid, mode="same") * spacing
    error = fftconvolve(ray_pdf, error_kernel_grid, mode="same") * spacing
    ideal = np.maximum(ideal, 0.0)
    error = np.maximum(error, 0.0)
    ideal_area = trapezoid(ideal, target)
    error_area = trapezoid(error, target)
    if ideal_area > 0:
        ideal /= ideal_area
    if error_area > 0:
        error /= error_area
    peak_ratio = float(np.max(error) / np.max(ideal))
    ideal /= np.max(ideal)
    error /= np.max(error)
    coordinates_um = target * 1e6
    ideal_sigma, ideal_fit_fwhm = _gaussian_fit_size(coordinates_um, ideal)
    error_sigma, error_fit_fwhm = _gaussian_fit_size(coordinates_um, error)
    result = SimulationResult(
        coordinates_um,
        ideal,
        error,
        _fwhm(coordinates_um, ideal),
        _fwhm(coordinates_um, error),
        _rms_width(coordinates_um, ideal),
        _rms_width(coordinates_um, error),
        ideal_sigma,
        ideal_fit_fwhm,
        error_sigma,
        error_fit_fwhm,
        effective_length * 1e3,
        divergence_width * 1e6,
        "Hybrid",
        0.0,
        peak_ratio,
    )
    return _with_quality_diagnostics(result, actual_ray_count=mirror_rays.size, actual_pupil_samples=kernel_x.size)


def _stationary_field(
    detector_m: FloatArray,
    mirror_m: FloatArray,
    heights_m: FloatArray,
    p_m: float,
    q_m: float,
    grazing_rad: float,
    wavelength_m: float,
    illumination: FloatArray,
    placement_p_m: float = None,
    placement_q_m: float = None,
    placement_grazing_rad: float = None,
    placement_outgoing_rad: float = None,
) -> FloatArray:
    sag, design_slope = exact_conic_sag_slope(mirror_m, p_m, q_m, grazing_rad)
    mirror_points = np.column_stack((mirror_m, sag))
    actual_p = p_m if placement_p_m is None else placement_p_m
    actual_q = q_m if placement_q_m is None else placement_q_m
    actual_grazing = grazing_rad if placement_grazing_rad is None else placement_grazing_rad
    actual_outgoing = actual_grazing if placement_outgoing_rad is None else placement_outgoing_rad
    cosine = np.cos(actual_grazing)
    sine = np.sin(actual_grazing)
    outgoing = np.array([np.cos(actual_outgoing), np.sin(actual_outgoing)])
    focus = actual_q * outgoing
    transverse = np.array([-np.sin(actual_outgoing), np.cos(actual_outgoing)])
    if np.isfinite(actual_p):
        source = np.array([-actual_p * cosine, actual_p * sine])
        incident_vectors = mirror_points - source
        incident_distance = np.linalg.norm(incident_vectors, axis=1)
        incident_unit = incident_vectors / incident_distance[:, None]
        reference_in = actual_p
    else:
        incident_unit = np.repeat(np.array([[cosine, -sine]]), mirror_m.size, axis=0)
        incident_distance = mirror_points @ incident_unit[0]
        reference_in = 0.0
    normals = np.column_stack((-design_slope, np.ones_like(design_slope)))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    grazing_local = np.arcsin(np.clip(np.abs(np.sum(incident_unit * normals, axis=1)), 0.0, 1.0))
    phase_error = -4.0 * np.pi * heights_m * np.sin(grazing_local) / wavelength_m
    k = 2.0 * np.pi / wavelength_m
    field = np.empty(detector_m.size, dtype=complex)
    for start in range(0, detector_m.size, 128):
        stop = min(start + 128, detector_m.size)
        detector_points = focus + detector_m[start:stop, None] * transverse
        outgoing_distance = np.linalg.norm(detector_points[:, None, :] - mirror_points[None, :, :], axis=2)
        optical_path = incident_distance[None, :] + outgoing_distance - (reference_in + actual_q)
        integrand = illumination[None, :] * np.exp(1j * (k * optical_path + phase_error[None, :]))
        field[start:stop] = trapezoid(integrand, mirror_m, axis=1)
    return field


def stationary_phase(profile: Profile, parameters: RayMappingParameters) -> SimulationResult:
    if profile.kind == "psd":
        raise ValueError("Stationary phase requires a height-error or slope-error profile, not a PSD")
    coordinates_m, heights_m, slopes = _profile_errors(profile, parameters.input_kind)
    coordinates_m -= (coordinates_m[0] + coordinates_m[-1]) / 2.0
    profile_length = coordinates_m[-1] - coordinates_m[0]
    requested = parameters.mirror_length_mm * 1e-3
    effective_length = min(requested, profile_length) if requested > 0 else profile_length
    half_length = effective_length / 2.0
    samples = max(128, int(parameters.pupil_samples))
    mirror = np.linspace(-half_length, half_length, samples)
    heights = np.interp(mirror, coordinates_m, heights_m)
    slopes_on_mirror = np.interp(mirror, coordinates_m, slopes)
    design_grazing = parameters.theta_mrad * 1e-3
    grazing = parameters.actual_theta_rad
    wavelength = photon_wavelength_m(parameters.photon_energy_kev)
    acceptance = effective_length * np.sin(grazing) / parameters.actual_p_m if np.isfinite(parameters.actual_p_m) else 0.0
    divergence = parameters.divergence_width_urad * 1e-6
    illumination = np.ones_like(mirror)
    if divergence > 0:
        ray_angle = mirror * np.sin(grazing) / parameters.actual_p_m if np.isfinite(parameters.actual_p_m) else np.zeros_like(mirror)
        if parameters.divergence_kind == "gaussian":
            illumination = np.exp(-0.25 * (ray_angle / divergence) ** 2)
        else:
            illumination = (np.abs(ray_angle) <= divergence / 2.0).astype(float)
    if np.count_nonzero(illumination) < 8:
        raise ValueError("Divergence illuminates too little of the mirror aperture")
    projected_width = effective_length * np.sin(grazing)
    propagation_distance = parameters.actual_q_m + parameters.detector_offset_um * 1e-6
    if propagation_distance <= 0:
        raise ValueError("Detector offset must leave a positive propagation distance")
    diffraction_sigma = 0.38 * wavelength * propagation_distance / projected_width
    source_sigma = propagation_distance / parameters.actual_p_m * parameters.source_sigma_um * 1e-6 if parameters.source_size_kind == "gaussian" and np.isfinite(parameters.actual_p_m) else 0.0
    slope_width = 2.0 * propagation_distance * float(np.std(slopes_on_mirror))
    half_range = parameters.detector_half_range_um * 1e-6 or 10.0 * max(diffraction_sigma, source_sigma, slope_width, 1e-10)
    detector_count = max(parameters.detector_bins, 1001)
    detector_count = min(detector_count, 4001)
    if detector_count % 2 == 0:
        detector_count += 1
    detector = np.linspace(-half_range, half_range, detector_count)
    ideal_field = _stationary_field(detector, mirror, np.zeros_like(heights), parameters.p_m, parameters.q_m, design_grazing, wavelength, illumination, parameters.actual_p_m, propagation_distance, parameters.incident_theta_rad, parameters.outgoing_theta_rad)
    error_field = _stationary_field(detector, mirror, heights, parameters.p_m, parameters.q_m, design_grazing, wavelength, illumination, parameters.actual_p_m, propagation_distance, parameters.incident_theta_rad, parameters.outgoing_theta_rad)
    ideal = np.abs(ideal_field) ** 2
    error = np.abs(error_field) ** 2
    spacing = detector[1] - detector[0]
    if source_sigma > 0:
        ideal = gaussian_filter1d(ideal, source_sigma / spacing, mode="constant", truncate=5.0)
        error = gaussian_filter1d(error, source_sigma / spacing, mode="constant", truncate=5.0)
    ideal_area = trapezoid(ideal, detector)
    error_area = trapezoid(error, detector)
    if ideal_area > 0:
        ideal /= ideal_area
    if error_area > 0:
        error /= error_area
    peak_ratio = float(np.max(error) / np.max(ideal))
    ideal /= np.max(ideal)
    error /= np.max(error)
    coordinates_um = detector * 1e6
    ideal_sigma, ideal_fit_fwhm = _gaussian_fit_size(coordinates_um, ideal)
    error_sigma, error_fit_fwhm = _gaussian_fit_size(coordinates_um, error)
    result = SimulationResult(
        coordinates_um,
        ideal,
        error,
        _fwhm(coordinates_um, ideal),
        _fwhm(coordinates_um, error),
        _rms_width(coordinates_um, ideal),
        _rms_width(coordinates_um, error),
        ideal_sigma,
        ideal_fit_fwhm,
        error_sigma,
        error_fit_fwhm,
        effective_length * 1e3,
        (divergence if divergence > 0 else acceptance) * 1e6,
        "Stationary phase",
        0.0,
        peak_ratio,
    )
    return _with_quality_diagnostics(result, actual_pupil_samples=mirror.size)


def _sigma_fresnel_reflectivity(grazing_rad: FloatArray, delta: float, beta: float) -> NDArray[np.complex128]:
    refractive_index = 1.0 - delta + 1j * beta
    sine = np.sin(grazing_rad)
    root = np.lib.scimath.sqrt(refractive_index**2 - np.cos(grazing_rad) ** 2)
    return (sine - root) / (sine + root)


def _kirchhoff_field(
    detector: FloatArray,
    pupil: FloatArray,
    pupil_height: FloatArray,
    local_grazing: FloatArray,
    reflectivity: NDArray[np.complex128],
    q_m: float,
    detector_offset_m: float,
    wavelength_m: float,
    phase_error: FloatArray,
) -> NDArray[np.complex128]:
    focus_distance = q_m + detector_offset_m
    pupil_longitudinal = np.zeros_like(pupil)
    distance_focus = np.sqrt(pupil**2 + q_m**2)
    k = 2.0 * np.pi / wavelength_m
    result = np.empty(detector.size, dtype=complex)
    for start in range(0, detector.size, 128):
        stop = min(start + 128, detector.size)
        transverse = detector[start:stop, None] - pupil[None, :]
        longitudinal = focus_distance - pupil_longitudinal[None, :]
        distance_detector = np.sqrt(transverse**2 + longitudinal**2)
        cos_detector = longitudinal / distance_detector
        cos_wavefront = q_m / distance_focus
        obliquity = cos_detector + cos_wavefront[None, :]
        phase = k * (distance_detector - distance_focus[None, :] - detector_offset_m) + phase_error[None, :]
        integrand = reflectivity[None, :] * np.exp(1j * phase) * obliquity / (distance_focus[None, :] * distance_detector)
        result[start:stop] = trapezoid(integrand, pupil, axis=1)
    return result


def _kirchhoff_mirror_field(
    detector: FloatArray,
    mirror_coordinates: FloatArray,
    mirror_points: FloatArray,
    source_point: FloatArray,
    incident_axis: FloatArray,
    detector_center: FloatArray,
    detector_axis: FloatArray,
    detector_transverse: FloatArray,
    normals: FloatArray,
    wavelength_m: float,
    phase_error: FloatArray,
    incident_amplitude: FloatArray,
) -> NDArray[np.complex128]:
    if source_point is None:
        incident_distance = mirror_points @ incident_axis
        incident_unit = np.repeat(incident_axis[None, :], mirror_points.shape[0], axis=0)
        reference_in = 0.0
    else:
        incident_vectors = mirror_points - source_point
        incident_distance = np.linalg.norm(incident_vectors, axis=1)
        incident_unit = incident_vectors / incident_distance[:, None]
        reference_in = float(np.linalg.norm(source_point))
    k = 2.0 * np.pi / wavelength_m
    result = np.empty(detector.size, dtype=complex)
    for start in range(0, detector.size, 128):
        stop = min(start + 128, detector.size)
        detector_points = detector_center + detector[start:stop, None] * detector_transverse
        outgoing_vectors = detector_points[:, None, :] - mirror_points[None, :, :]
        outgoing_distance = np.linalg.norm(outgoing_vectors, axis=2)
        outgoing_unit = outgoing_vectors / outgoing_distance[:, :, None]
        cos_incident = np.abs(np.sum(incident_unit * normals, axis=1))
        cos_outgoing = np.abs(np.sum(outgoing_unit * normals[None, :, :], axis=2))
        obliquity = cos_incident[None, :] + cos_outgoing
        reference_out = float(np.linalg.norm(detector_center))
        phase = k * (incident_distance[None, :] + outgoing_distance - reference_in - reference_out) + phase_error[None, :]
        if source_point is None:
            amplitude = obliquity / np.sqrt(np.maximum(outgoing_distance, np.finfo(float).eps))
        else:
            amplitude = obliquity / np.sqrt(np.maximum(incident_distance[None, :] * outgoing_distance, np.finfo(float).eps))
        result[start:stop] = trapezoid(amplitude * incident_amplitude[None, :] * np.exp(1j * phase), mirror_coordinates, axis=1)
    return result


def fresnel_kirchhoff(profile: Profile, parameters: RayMappingParameters) -> SimulationResult:
    if profile.kind == "psd":
        raise ValueError("Fresnel–Kirchhoff requires a height-error or slope-error profile, not a PSD")
    coordinates_m, heights_m, slopes = _profile_errors(profile, parameters.input_kind)
    coordinates_m -= (coordinates_m[0] + coordinates_m[-1]) / 2.0
    profile_length = coordinates_m[-1] - coordinates_m[0]
    requested = parameters.mirror_length_mm * 1e-3
    effective_length = min(requested, profile_length) if requested > 0 else profile_length
    mirror = np.linspace(-effective_length / 2.0, effective_length / 2.0, max(2048, parameters.pupil_samples))
    heights = np.interp(mirror, coordinates_m, heights_m)
    errors_slopes = np.interp(mirror, coordinates_m, slopes)
    design_grazing = parameters.theta_mrad * 1e-3
    grazing = parameters.actual_theta_rad
    sag, design_slopes = exact_conic_sag_slope(mirror, parameters.p_m, parameters.q_m, design_grazing)
    incident_cosine, incident_sine = np.cos(parameters.incident_theta_rad), np.sin(parameters.incident_theta_rad)
    outgoing_cosine, outgoing_sine = np.cos(parameters.outgoing_theta_rad), np.sin(parameters.outgoing_theta_rad)
    focus = np.array([parameters.actual_q_m * outgoing_cosine, parameters.actual_q_m * outgoing_sine])
    source = np.array([-parameters.actual_p_m * incident_cosine, parameters.actual_p_m * incident_sine]) if np.isfinite(parameters.actual_p_m) else None
    points = np.column_stack((mirror, sag))
    ideal_normals = np.column_stack((-design_slopes, np.ones_like(design_slopes)))
    ideal_normals /= np.linalg.norm(ideal_normals, axis=1)[:, None]
    if source is None:
        incident = np.repeat(np.array([[incident_cosine, -incident_sine]]), mirror.size, axis=0)
    else:
        incident = points - source
        incident /= np.linalg.norm(incident, axis=1)[:, None]
    outgoing_axis = np.array([outgoing_cosine, outgoing_sine])
    transverse_axis = np.array([-outgoing_sine, outgoing_cosine])
    error_angles = np.arctan2(ideal_normals[:, 1], ideal_normals[:, 0]) + errors_slopes
    error_normals = np.column_stack((np.cos(error_angles), np.sin(error_angles)))
    error_grazing = np.arcsin(np.clip(np.abs(np.sum(incident * error_normals, axis=1)), 0.0, 1.0))
    wavelength = photon_wavelength_m(parameters.photon_energy_kev)
    phase_error = -4.0 * np.pi * heights * np.sin(error_grazing) / wavelength
    detector_offset = parameters.detector_offset_um * 1e-6
    projected_width = effective_length * np.sin(grazing)
    diffraction = 0.8859 * wavelength * (parameters.actual_q_m + detector_offset) / projected_width
    source_sigma = parameters.actual_q_m / parameters.actual_p_m * parameters.source_sigma_um * 1e-6 if parameters.source_size_kind == "gaussian" and np.isfinite(parameters.actual_p_m) else 0.0
    half_range = parameters.detector_half_range_um * 1e-6 or 10.0 * max(diffraction, source_sigma, 1e-10)
    detector_count = max(parameters.detector_bins, 1001)
    if detector_count % 2 == 0:
        detector_count += 1
    detector = np.linspace(-half_range, half_range, detector_count)
    detector_center = focus + detector_offset * outgoing_axis
    source_point = source
    incident_axis = np.array([incident_cosine, -incident_sine])
    divergence = parameters.divergence_width_urad * 1e-6
    illumination = np.ones_like(mirror)
    if divergence > 0 and np.isfinite(parameters.actual_p_m):
        ray_angle = mirror * np.sin(grazing) / parameters.actual_p_m
        if parameters.divergence_kind == "gaussian":
            illumination = np.exp(-0.25 * (ray_angle / divergence) ** 2)
        else:
            illumination = (np.abs(ray_angle) <= divergence / 2.0).astype(float)
    if np.count_nonzero(illumination) < 8:
        raise ValueError("Divergence illuminates too little of the mirror aperture")
    ideal_field = _kirchhoff_mirror_field(detector, mirror, points, source_point, incident_axis, detector_center, outgoing_axis, transverse_axis, ideal_normals, wavelength, np.zeros_like(heights), illumination)
    error_field = _kirchhoff_mirror_field(detector, mirror, points, source_point, incident_axis, detector_center, outgoing_axis, transverse_axis, error_normals, wavelength, phase_error, illumination)
    ideal_raw = np.abs(ideal_field) ** 2
    error_raw = np.abs(error_field) ** 2
    if source_sigma > 0:
        spacing = detector[1] - detector[0]
        ideal_raw = gaussian_filter1d(ideal_raw, source_sigma / spacing, mode="constant", truncate=5.0)
        error_raw = gaussian_filter1d(error_raw, source_sigma / spacing, mode="constant", truncate=5.0)
    ideal_peak = np.max(ideal_raw)
    error_peak = np.max(error_raw)
    peak_ratio = float(error_peak / ideal_peak)
    ideal = ideal_raw / ideal_peak
    error = error_raw / error_peak
    coordinates_um = detector * 1e6
    ideal_sigma, ideal_fit_fwhm = _gaussian_fit_size(coordinates_um, ideal)
    error_sigma, error_fit_fwhm = _gaussian_fit_size(coordinates_um, error)
    result = SimulationResult(
        coordinates_um, ideal, error,
        _fwhm(coordinates_um, ideal), _fwhm(coordinates_um, error),
        _rms_width(coordinates_um, ideal), _rms_width(coordinates_um, error),
        ideal_sigma, ideal_fit_fwhm, error_sigma, error_fit_fwhm,
        effective_length * 1e3,
        (parameters.divergence_width_urad if parameters.divergence_width_urad > 0 else effective_length * np.sin(grazing) / parameters.actual_p_m * 1e6 if np.isfinite(parameters.actual_p_m) else 0.0),
        "Fresnel–Kirchhoff", 0.0, peak_ratio, "independent_peak",
    )
    return _with_quality_diagnostics(result, actual_pupil_samples=mirror.size)


def _profiles_from_rays(
    ideal_positions: FloatArray,
    error_positions: FloatArray,
    effective_length_m: float,
    divergence_width: float,
    slopes: FloatArray,
    detector_bins: int,
    q_m: float,
    method: str,
    expected_sigma_m: float = 0.0,
    detector_half_range_um: float = 0.0,
) -> SimulationResult:
    combined = np.concatenate((ideal_positions, error_positions))
    low, high = np.quantile(combined, (0.001, 0.999))
    if not np.isfinite(low + high):
        raise ValueError("Ray mapping produced non-finite detector coordinates")
    if high <= low:
        width = max(1e-9, 2.0 * q_m * np.std(slopes))
        low, high = -width, width
    margin = max((high - low) * 0.05, 1e-12)
    if expected_sigma_m > 0:
        detector_bins = max(detector_bins, int(np.ceil((high - low + 2.0 * margin) / (expected_sigma_m / 12.0))))
        detector_bins = min(detector_bins, 20001)
        if detector_bins % 2 == 0:
            detector_bins += 1
    if detector_half_range_um > 0:
        low, high = -detector_half_range_um * 1e-6, detector_half_range_um * 1e-6
        margin = 0.0
    edges = np.linspace(low - margin, high + margin, detector_bins + 1)
    centers_m = (edges[:-1] + edges[1:]) / 2.0
    ideal = _normalized_histogram(ideal_positions, edges)
    with_error = _normalized_histogram(error_positions, edges)
    peak_ratio = float(np.max(with_error) / np.max(ideal))
    ideal /= np.max(ideal)
    with_error /= np.max(with_error)
    coordinates_um = centers_m * 1e6
    ideal_gaussian_sigma, ideal_gaussian_fwhm = _gaussian_fit_size(coordinates_um, ideal)
    error_gaussian_sigma, error_gaussian_fwhm = _gaussian_fit_size(coordinates_um, with_error)
    result = SimulationResult(
        coordinates_um,
        ideal,
        with_error,
        _fwhm(coordinates_um, ideal),
        _fwhm(coordinates_um, with_error),
        _rms_width(coordinates_um, ideal),
        _rms_width(coordinates_um, with_error),
        ideal_gaussian_sigma,
        ideal_gaussian_fwhm,
        error_gaussian_sigma,
        error_gaussian_fwhm,
        effective_length_m * 1e3,
        divergence_width * 1e6,
        method,
        expected_sigma_m * 1e6,
        peak_ratio,
    )
    return _with_quality_diagnostics(result, actual_ray_count=min(ideal_positions.size, error_positions.size))


def _simulate_two_cases(profile: Profile, method: str, parameters: RayMappingParameters) -> SimulationResult:
    if method == "Ray mapping":
        return ray_mapping(profile, parameters)
    if method == "Ray tracing":
        return ray_tracing(profile, parameters)
    if method == "Hybrid":
        return hybrid(profile, parameters)
    if method == "Stationary phase":
        return stationary_phase(profile, parameters)
    if method == "Fresnel–Kirchhoff":
        return fresnel_kirchhoff(profile, parameters)
    raise ValueError(f"Unknown simulation method: {method}")


def _profile_metrics(coordinates: FloatArray, values: FloatArray) -> Tuple[float, float, float, float]:
    sigma, gaussian_fwhm = _gaussian_fit_size(coordinates, values)
    return _fwhm(coordinates, values), _rms_width(coordinates, values), sigma, gaussian_fwhm


def _area_preserving_resample(source: FloatArray, values: FloatArray, target: FloatArray) -> FloatArray:
    if source.size < 2:
        return np.zeros_like(target)
    cumulative = np.concatenate(([0.0], cumulative_trapezoid(values, source)))
    edges = np.empty(target.size + 1)
    edges[1:-1] = 0.5 * (target[:-1] + target[1:])
    edges[0] = target[0] - 0.5 * (target[1] - target[0])
    edges[-1] = target[-1] + 0.5 * (target[-1] - target[-2])
    edge_integrals = np.interp(edges, source, cumulative, left=0.0, right=cumulative[-1])
    return np.maximum(np.diff(edge_integrals) / np.diff(edges), 0.0)


def _apply_final_detector_range(result: SimulationResult, half_range_um: float) -> SimulationResult:
    if half_range_um <= 0:
        return result
    count = result.coordinates_um.size
    coordinates = np.linspace(-half_range_um, half_range_um, count)

    def resample(values):
        if values is None:
            return None
        return _area_preserving_resample(result.coordinates_um, values, coordinates)

    ideal = resample(result.ideal)
    error = resample(result.with_error)
    misalignment = resample(result.with_misalignment)
    combined = resample(result.with_misalignment_and_error)
    def captured(original, sampled):
        if original is None or sampled is None:
            return 1.0
        total = trapezoid(original, result.coordinates_um)
        return float(np.clip(trapezoid(sampled, coordinates) / total, 0.0, 1.0)) if total > 0 else 0.0

    ideal_metrics = _profile_metrics(coordinates, ideal)
    error_metrics = _profile_metrics(coordinates, error)
    misalignment_metrics = _profile_metrics(coordinates, misalignment) if misalignment is not None else (0.0, 0.0, 0.0, 0.0)
    combined_metrics = _profile_metrics(coordinates, combined) if combined is not None else (0.0, 0.0, 0.0, 0.0)
    updated = replace(
        result,
        coordinates_um=coordinates,
        ideal=ideal,
        with_error=error,
        with_misalignment=misalignment,
        with_misalignment_and_error=combined,
        ideal_fwhm_um=ideal_metrics[0], ideal_rms_um=ideal_metrics[1], ideal_gaussian_sigma_um=ideal_metrics[2], ideal_gaussian_fwhm_um=ideal_metrics[3],
        error_fwhm_um=error_metrics[0], error_rms_um=error_metrics[1], error_gaussian_sigma_um=error_metrics[2], error_gaussian_fwhm_um=error_metrics[3],
        misalignment_fwhm_um=misalignment_metrics[0], misalignment_rms_um=misalignment_metrics[1], misalignment_gaussian_sigma_um=misalignment_metrics[2], misalignment_gaussian_fwhm_um=misalignment_metrics[3],
        misalignment_error_fwhm_um=combined_metrics[0], misalignment_error_rms_um=combined_metrics[1], misalignment_error_gaussian_sigma_um=combined_metrics[2], misalignment_error_gaussian_fwhm_um=combined_metrics[3],
        ideal_captured_power=captured(result.ideal, ideal), error_captured_power=captured(result.with_error, error),
        misalignment_captured_power=captured(result.with_misalignment, misalignment), misalignment_error_captured_power=captured(result.with_misalignment_and_error, combined),
    )
    return _with_quality_diagnostics(updated)


def simulate(profile: Profile, method: str, parameters: RayMappingParameters, comparison_mode: str = "full") -> SimulationResult:
    if comparison_mode not in ("focus", "misalignment", "full"):
        raise ValueError("Comparison mode must be focus, misalignment, or full")
    nominal_parameters = replace(parameters, delta_p_m=0.0, delta_q_m=0.0, delta_theta_mrad=0.0)
    nominal = _simulate_two_cases(profile, method, nominal_parameters)
    if comparison_mode == "focus":
        return _with_quality_diagnostics(_apply_final_detector_range(replace(nominal, comparison_mode="focus"), parameters.detector_half_range_um))
    misaligned = _simulate_two_cases(profile, method, parameters)
    low = min(nominal.coordinates_um[0], misaligned.coordinates_um[0])
    high = max(nominal.coordinates_um[-1], misaligned.coordinates_um[-1])
    nominal_spacing = float(np.min(np.diff(nominal.coordinates_um)))
    misaligned_spacing = float(np.min(np.diff(misaligned.coordinates_um)))
    spacing = min(nominal_spacing, misaligned_spacing)
    count = max(nominal.coordinates_um.size, misaligned.coordinates_um.size, int(np.ceil((high - low) / spacing)) + 1)
    count = min(count, 100001)
    coordinates = np.linspace(low, high, count)

    def interpolate(source_coordinates, values):
        return _area_preserving_resample(source_coordinates, values, coordinates)

    ideal = interpolate(nominal.coordinates_um, nominal.ideal)
    error = interpolate(nominal.coordinates_um, nominal.with_error)
    placement = interpolate(misaligned.coordinates_um, misaligned.ideal)
    combined = interpolate(misaligned.coordinates_um, misaligned.with_error)
    placement_metrics = _profile_metrics(coordinates, placement)
    combined_metrics = _profile_metrics(coordinates, combined)
    ideal_metrics = _profile_metrics(coordinates, ideal)
    error_metrics = _profile_metrics(coordinates, error)
    result = replace(
        nominal,
        coordinates_um=coordinates,
        ideal=ideal,
        with_error=error,
        ideal_fwhm_um=ideal_metrics[0], ideal_rms_um=ideal_metrics[1], ideal_gaussian_sigma_um=ideal_metrics[2], ideal_gaussian_fwhm_um=ideal_metrics[3],
        error_fwhm_um=error_metrics[0], error_rms_um=error_metrics[1], error_gaussian_sigma_um=error_metrics[2], error_gaussian_fwhm_um=error_metrics[3],
        with_misalignment=placement,
        with_misalignment_and_error=combined,
        misalignment_fwhm_um=placement_metrics[0], misalignment_rms_um=placement_metrics[1], misalignment_gaussian_sigma_um=placement_metrics[2], misalignment_gaussian_fwhm_um=placement_metrics[3],
        misalignment_error_fwhm_um=combined_metrics[0], misalignment_error_rms_um=combined_metrics[1], misalignment_error_gaussian_sigma_um=combined_metrics[2], misalignment_error_gaussian_fwhm_um=combined_metrics[3],
        comparison_mode=comparison_mode,
    )
    if comparison_mode == "misalignment":
        result = replace(result, with_misalignment_and_error=None)
    return _with_quality_diagnostics(_apply_final_detector_range(result, parameters.detector_half_range_um))
