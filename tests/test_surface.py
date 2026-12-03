from pathlib import Path

import h5py
import numpy as np
import pytest
from openpyxl import Workbook
from PIL import Image

from mirrorsuite.surface import (
    Profile,
    Surface,
    assign_profile_pixel_size,
    calculate_psd,
    centralize_profile_coordinates,
    crop_profile,
    extract_profiles,
    export_okona_height,
    export_okona_psd,
    gaussian_smooth_profile,
    height_to_slope_profile,
    integrate_surface,
    load_analysis_config,
    load_dataset,
    load_datasets,
    load_excel_profile,
    profile_from_pasted_data,
    profile_from_pasted_table,
    profile_to_surface,
    psd_frequency_to_wavelength,
    psd_log_fit,
    psd_log_slope,
    psd_wavelength_to_frequency,
    read_surface,
    remove_polynomial_profile,
    resample_uniform_profile,
    rms_height,
    rms_profile_values,
    rms_slope,
    scale_profile_values,
    save_analysis_config,
    slope_to_height_profile,
    strehl_ratio,
    strehl_study,
    surface_from_pasted_data,
    surface_statistics,
    synthesize_profile,
    write_profile,
    write_surface,
)


def test_surface_round_trip(tmp_path: Path) -> None:
    surface = Surface(np.linspace(-1, 1, 4), np.linspace(2, 3, 3), np.arange(12).reshape(4, 3), "measured mirror", "mm", "µm", "nm")
    path = tmp_path / "surface.dat"
    write_surface(surface, path)
    loaded = read_surface(path)
    np.testing.assert_allclose(loaded.x, surface.x)
    np.testing.assert_allclose(loaded.y, surface.y)
    np.testing.assert_allclose(loaded.z, surface.z)
    assert (loaded.name, loaded.x_unit, loaded.y_unit, loaded.z_unit) == ("measured mirror", "mm", "µm", "nm")


def test_read_surface_legacy_unitless_file(tmp_path: Path) -> None:
    path = tmp_path / "legacy.dat"
    path.write_text("2 2\n10 20\n0 1 2\n1 3 4\n", encoding="utf-8")
    loaded = read_surface(path)
    assert (loaded.name, loaded.x_unit, loaded.y_unit, loaded.z_unit) == ("legacy", "", "", "")
    np.testing.assert_array_equal(loaded.z, [[1, 2], [3, 4]])


def test_load_csv_profile(tmp_path: Path) -> None:
    path = tmp_path / "profile.csv"
    path.write_text("coordinate,value\n2,20\n0,10\n1,15\n", encoding="utf-8")
    loaded = load_dataset(path)
    assert isinstance(loaded, Profile)
    np.testing.assert_array_equal(loaded.coordinates, [0, 1, 2])
    np.testing.assert_array_equal(loaded.values, [10, 15, 20])


def test_pasted_profile_coordinates_or_pixel_size() -> None:
    pixel = profile_from_pasted_data([0.5], [1, 2, 3], "p", "mm", "nm", "height")
    np.testing.assert_array_equal(pixel.coordinates, [-0.5, 0, 0.5])
    coordinates = profile_from_pasted_data([2, 1, 0], [20, 10, 0], "p", "mm", "nm", "height")
    np.testing.assert_array_equal(coordinates.coordinates, [0, 1, 2])
    np.testing.assert_array_equal(coordinates.values, [0, 10, 20])


def test_pasted_two_column_table_and_blank_pixel_rows() -> None:
    coordinates = profile_from_pasted_table([[2, 20], [1, 10], [0, 0]], "p", "mm", "nm", "height")
    np.testing.assert_array_equal(coordinates.coordinates, [0, 1, 2])
    pixel = profile_from_pasted_table([[0.5, 1], [None, 2], [None, 3]], "p", "mm", "nm", "height")
    np.testing.assert_array_equal(pixel.coordinates, [-0.5, 0, 0.5])
    np.testing.assert_array_equal(pixel.values, [1, 2, 3])


def test_pasted_profile_averages_duplicate_coordinates() -> None:
    profile = profile_from_pasted_table([[0, 1], [0, 3], [1, 5], [2, 7]], "p", "mm", "nm", "height")
    np.testing.assert_array_equal(profile.coordinates, [0, 1, 2])
    np.testing.assert_array_equal(profile.values, [2, 5, 7])


def test_pasted_surface_coordinates_or_pixel_size() -> None:
    surface = surface_from_pasted_data([0.5], [2], [[1, 2, 3], [4, 5, 6]], "s", "mm", "mm", "nm")
    np.testing.assert_array_equal(surface.x, [-0.25, 0.25])
    np.testing.assert_array_equal(surface.y, [-2, 0, 2])
    np.testing.assert_array_equal(surface.z, [[1, 2, 3], [4, 5, 6]])
    assert surface.z_unit == "nm"


def test_load_coordinate_matrix(tmp_path: Path) -> None:
    path = tmp_path / "surface.csv"
    path.write_text(",10,20\n0,1,2\n1,3,4\n2,5,6\n", encoding="utf-8")
    loaded = load_dataset(path)
    assert isinstance(loaded, Surface)
    np.testing.assert_array_equal(loaded.x, [0, 1, 2])
    np.testing.assert_array_equal(loaded.y, [10, 20])
    np.testing.assert_array_equal(loaded.z, [[1, 2], [3, 4], [5, 6]])


def test_load_xyz_text(tmp_path: Path) -> None:
    path = tmp_path / "surface.txt"
    path.write_text("0 10 1\n0 20 2\n1 10 3\n1 20 4\n", encoding="utf-8")
    loaded = load_dataset(path)
    assert isinstance(loaded, Surface)
    np.testing.assert_array_equal(loaded.z, [[1, 2], [3, 4]])


def test_load_hdf_surface(tmp_path: Path) -> None:
    path = tmp_path / "surface.h5"
    with h5py.File(path, "w") as stream:
        stream["x"] = [0, 1, 2]
        stream["y"] = [10, 20]
        stream["z"] = [[1, 2], [3, 4], [5, 6]]
    loaded = load_dataset(path)
    assert isinstance(loaded, Surface)
    np.testing.assert_array_equal(loaded.z, [[1, 2], [3, 4], [5, 6]])


def test_load_grayscale_tiff_surface(tmp_path: Path) -> None:
    path = tmp_path / "surface.tif"
    pixels = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint16)
    Image.fromarray(pixels).save(path)
    loaded = load_dataset(path)
    assert isinstance(loaded, Surface)
    np.testing.assert_array_equal(loaded.x, [0, 1])
    np.testing.assert_array_equal(loaded.y, [0, 1, 2])
    np.testing.assert_array_equal(loaded.z, pixels)
    assert loaded.x_unit == "pixel"
    assert loaded.y_unit == "pixel"
    assert loaded.z_unit == "pixel value"


def test_reject_color_tiff_surface(tmp_path: Path) -> None:
    path = tmp_path / "color.tiff"
    Image.fromarray(np.zeros((2, 3, 3), dtype=np.uint8)).save(path)
    with pytest.raises(ValueError, match="Color TIFF"):
        load_dataset(path)


def test_load_float32_tiff_preserves_nan_mask(tmp_path: Path) -> None:
    path = tmp_path / "float32.tiff"
    pixels = np.array([[np.nan, 1.25], [np.inf, -np.inf]], dtype=np.float32)
    Image.fromarray(pixels).save(path)
    loaded = load_dataset(path)
    assert isinstance(loaded, Surface)
    assert loaded.z.dtype == np.float64
    assert np.isnan(loaded.z[0, 0])
    assert loaded.z[0, 1] == 1.25
    assert np.isposinf(loaded.z[1, 0])


def test_masked_surface_analysis_ignores_nonfinite_pixels() -> None:
    surface = Surface(
        np.arange(3.0),
        np.arange(3.0),
        np.array([[0.0, np.nan, 2.0], [1.0, 2.0, np.inf], [2.0, 3.0, 4.0]]),
        "masked",
        "mm",
        "mm",
        "nm",
    )
    along_x, along_y = extract_profiles(surface, 1.0, 1.0)
    np.testing.assert_array_equal(along_x.values, [2.0, 3.0])
    np.testing.assert_array_equal(along_y.values, [1.0, 2.0])
    integrated_x = integrate_surface(surface, "x")
    assert np.all(np.isfinite(integrated_x.values))
    stats = surface_statistics(surface)
    assert np.isfinite(stats["rms_height"])
    assert np.isfinite(stats["rms_slope_x"])
    assert np.isfinite(stats["rms_slope_y"])


def test_load_hdf_surface_metadata_from_root_and_dataset_attributes(tmp_path: Path) -> None:
    path = tmp_path / "surface_metadata.h5"
    with h5py.File(path, "w") as stream:
        stream.attrs["name"] = "HDF mirror"
        x = stream.create_dataset("x", data=[0, 1, 2])
        y = stream.create_dataset("y", data=[10, 20])
        z = stream.create_dataset("z", data=[[1, 2], [3, 4], [5, 6]])
        x.attrs["units"] = "mm"
        y.attrs["unit"] = "µm"
        z.attrs["z_unit"] = "nm"
    loaded = load_dataset(path)
    assert isinstance(loaded, Surface)
    assert (loaded.name, loaded.x_unit, loaded.y_unit, loaded.z_unit) == ("HDF mirror", "mm", "µm", "nm")


def test_load_square_hdf_surface_does_not_transpose_ambiguous_matrix(tmp_path: Path) -> None:
    path = tmp_path / "square_surface.h5"
    z = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0], [100.0, 200.0, 300.0]])
    with h5py.File(path, "w") as stream:
        stream["x"] = [0, 1, 2]
        stream["y"] = [10, 20, 30]
        stream["z"] = z
    loaded = load_dataset(path)
    assert isinstance(loaded, Surface)
    np.testing.assert_array_equal(loaded.z, z)


def test_load_excel_profile(tmp_path: Path) -> None:
    path = tmp_path / "profile.xlsx"
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Profile"
    worksheet.append(["coordinate", "value"])
    worksheet.append([0, 10])
    worksheet.append([1, 15])
    worksheet.append([2, 20])
    workbook.save(path)
    workbook.close()
    loaded = load_dataset(path)
    assert isinstance(loaded, Profile)
    np.testing.assert_array_equal(loaded.coordinates, [0, 1, 2])
    np.testing.assert_array_equal(loaded.values, [10, 15, 20])


def test_load_excel_surface(tmp_path: Path) -> None:
    path = tmp_path / "surface.xlsx"
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append([None, 10, 20])
    worksheet.append([0, 1, 2])
    worksheet.append([1, 3, 4])
    worksheet.append([2, 5, 6])
    workbook.save(path)
    workbook.close()
    loaded = load_dataset(path)
    assert isinstance(loaded, Surface)
    np.testing.assert_array_equal(loaded.z, [[1, 2], [3, 4], [5, 6]])


def test_load_wide_excel_profiles(tmp_path: Path) -> None:
    path = tmp_path / "profiles.xlsx"
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append(["Measured", None, None, None, "Residual"])
    worksheet.append(["X (mm)", "Height (nm)", None, "X (m)", "Residual (m)"])
    worksheet.append([0, 1, None, 0, 0.1])
    worksheet.append([1, 2, None, 0.001, 0.2])
    worksheet.append([2, 3, None, 0.002, 0.3])
    workbook.save(path)
    workbook.close()
    loaded = load_datasets(path)
    assert len(loaded) >= 2
    assert all(isinstance(dataset, Profile) for dataset in loaded)


def test_select_excel_columns_and_convert_units(tmp_path: Path) -> None:
    path = tmp_path / "conversion.xlsx"
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Profiles"
    worksheet.append(["X (m)", "Measured (m)", "Residual (nm)"])
    worksheet.append([0, 1e-6, 10])
    worksheet.append([0.001, 2e-6, 20])
    worksheet.append([0.002, 3e-6, 30])
    workbook.save(path)
    workbook.close()
    loaded = load_excel_profile(path, "Profiles", 0, 1, 1000, 1e6, "mm", "µm", "Measured")
    np.testing.assert_allclose(loaded.coordinates, [0, 1, 2])
    np.testing.assert_allclose(loaded.values, [1, 2, 3])
    assert loaded.coordinate_unit == "mm"
    assert loaded.value_unit == "µm"


def test_extract_profiles_uses_nearest_coordinate() -> None:
    surface = Surface(np.array([0, 1, 2]), np.array([10, 20]), np.arange(6).reshape(3, 2), x_unit="mm", y_unit="µm", z_unit="nm")
    along_x, along_y = extract_profiles(surface, 1.2, 18)
    np.testing.assert_array_equal(along_x.values, surface.z[:, 1])
    np.testing.assert_array_equal(along_y.values, surface.z[1, :])
    assert (along_x.coordinate_unit, along_x.value_unit) == ("mm", "nm")
    assert (along_y.coordinate_unit, along_y.value_unit) == ("µm", "nm")


@pytest.mark.parametrize("compatibility", ["physical", "igor_source"])
def test_integrated_profiles_preserve_derived_units(compatibility: str) -> None:
    surface = Surface(np.array([0, 1, 2]), np.array([10, 20]), np.arange(6).reshape(3, 2), "mirror", "mm", "µm", "nm")
    along_x = integrate_surface(surface, "x", compatibility)
    along_y = integrate_surface(surface, "y", compatibility)
    assert (along_x.coordinate_unit, along_x.value_unit) == ("µm", "nm·mm")
    assert (along_y.coordinate_unit, along_y.value_unit) == ("mm", "nm·µm")


def test_rms_and_surface_slopes() -> None:
    x = np.linspace(0, 10, 101)
    profile = Profile(x, 2 * x + np.sin(x))
    assert rms_height(profile) > 0
    assert rms_slope(profile) > 0
    surface = profile_to_surface(profile, 3, 2, "x")
    stats = surface_statistics(surface)
    assert stats["rms_slope_x"] > 0
    assert stats["rms_slope_y"] == 0


def test_surface_statistics_are_si_aware_and_report_units() -> None:
    x_mm = np.linspace(0, 2, 21)
    y_um = np.linspace(0, 1000, 11)
    z_nm = 1000 * x_mm[:, None] + 2 * y_um[None, :]
    surface = Surface(x_mm, y_um, z_nm, x_unit="mm", y_unit="µm", z_unit="nm")
    stats = surface_statistics(surface)
    assert np.isclose(stats["rms_slope_x"], 1e-3)
    assert np.isclose(stats["rms_slope_y"], 2e-3)
    assert stats["rms_height_unit"] == "nm"
    assert stats["rms_slope_x_unit"] == "rad"
    assert stats["rms_slope_y_unit"] == "rad"


def test_surface_statistics_preserve_explicit_ratio_for_unknown_units() -> None:
    surface = Surface(np.arange(3.0), np.arange(2.0), np.arange(3.0)[:, None] * np.ones((1, 2)), x_unit="pixel", y_unit="pixel", z_unit="count")
    stats = surface_statistics(surface)
    assert stats["rms_slope_x_unit"] == "count/pixel"
    assert stats["rms_slope_y_unit"] == "count/pixel"


def test_rms_height_includes_dc_like_igor() -> None:
    profile = Profile(np.arange(5.0), np.full(5, 3.0))
    assert np.isclose(rms_height(profile), 3.0)


def test_gaussian_smoothing_preserves_profile_metadata() -> None:
    x = np.linspace(-10, 10, 1001)
    profile = Profile(x, np.sin(10 * x) + np.sin(x), "error", "mm", "nm", "profile")
    smoothed = gaussian_smooth_profile(profile, 0.5)
    np.testing.assert_array_equal(smoothed.coordinates, profile.coordinates)
    assert smoothed.coordinate_unit == "mm"
    assert smoothed.value_unit == "nm"
    assert smoothed.kind == profile.kind
    assert np.std(smoothed.values) < np.std(profile.values)


def test_gaussian_smoothing_rejects_nonuniform_grid_and_preserves_source_metadata() -> None:
    nonuniform = Profile(np.array([0.0, 1.0, 2.1, 3.0]), np.arange(4.0))
    with pytest.raises(ValueError, match="resample"):
        gaussian_smooth_profile(nonuniform, 0.5)
    profile = Profile(np.arange(8.0), np.arange(8.0), "psd", "1/mm", "nm²·mm", "psd", "height", "mm", "nm")
    smoothed = gaussian_smooth_profile(profile, 1.0)
    assert (smoothed.source_kind, smoothed.source_coordinate_unit, smoothed.source_value_unit) == ("height", "mm", "nm")


def test_uniform_resampling_preserves_range_count_and_metadata() -> None:
    profile = Profile(np.array([0.0, 0.5, 2.0, 4.0]), np.array([0.0, 1.0, 4.0, 8.0]), "height", "mm", "nm", "height")
    result = resample_uniform_profile(profile)
    assert result.coordinates.size == profile.coordinates.size
    assert result.coordinates[0] == profile.coordinates[0]
    assert result.coordinates[-1] == profile.coordinates[-1]
    np.testing.assert_allclose(np.diff(result.coordinates), 4.0 / 3.0)
    np.testing.assert_allclose(result.values, np.interp(result.coordinates, profile.coordinates, profile.values))
    assert result.coordinate_unit == "mm"
    assert result.value_unit == "nm"
    assert result.kind == "height"


def test_assign_profile_pixel_size_preserves_values_and_start() -> None:
    profile = Profile(np.array([2.0, 3.0, 4.0]), np.array([10.0, 20.0, 30.0]), "height", "mm", "nm", "height")
    result = assign_profile_pixel_size(profile, 0.25)
    np.testing.assert_array_equal(result.coordinates, [2.0, 2.25, 2.5])
    np.testing.assert_array_equal(result.values, profile.values)
    assert result.kind == "height"


def test_assign_profile_pixel_size_rejects_nonuniform_coordinates() -> None:
    profile = Profile(np.array([0.0, 1.0, 3.0]), np.arange(3.0))
    with pytest.raises(ValueError, match="uniform"):
        assign_profile_pixel_size(profile, 0.5)


def test_centralize_profile_coordinates_preserves_spacing_and_values() -> None:
    profile = Profile(np.array([2.0, 3.0, 4.0, 5.0]), np.arange(4.0), "slope", "mm", "µrad", "slope")
    result = centralize_profile_coordinates(profile)
    np.testing.assert_array_equal(result.coordinates, [-1.5, -0.5, 0.5, 1.5])
    np.testing.assert_array_equal(np.diff(result.coordinates), np.diff(profile.coordinates))
    np.testing.assert_array_equal(result.values, profile.values)
    assert result.kind == "slope"


def test_scale_profile_values_preserves_coordinates_and_metadata() -> None:
    profile = Profile(np.arange(3.0), np.array([1.0, -2.0, 3.0]), "height", "mm", "nm", "height", "source", "m", "m")
    result = scale_profile_values(profile, -2.5)
    np.testing.assert_array_equal(result.coordinates, profile.coordinates)
    np.testing.assert_allclose(result.values, [-2.5, 5.0, -7.5])
    assert result.coordinate_unit == "mm"
    assert result.value_unit == "nm"
    assert result.kind == "height"
    assert result.source_kind == "source"


def test_scale_profile_values_rejects_nonfinite_factor() -> None:
    profile = Profile(np.arange(2.0), np.ones(2))
    with pytest.raises(ValueError, match="finite"):
        scale_profile_values(profile, np.inf)


def test_psd_wavelength_frequency_coordinate_round_trip() -> None:
    wavelength = Profile(np.array([100.0, 200.0, 400.0]), np.array([1.0, 2.0, 3.0]), "psd", "um", "nm^2 * um", "psd")
    frequency = psd_wavelength_to_frequency(wavelength)
    assert frequency.coordinate_unit == "um^-1"
    np.testing.assert_allclose(frequency.coordinates, [1 / 400, 1 / 200, 1 / 100])
    np.testing.assert_array_equal(frequency.values, [3, 2, 1])
    restored = psd_frequency_to_wavelength(frequency)
    assert restored.coordinate_unit == "um"
    np.testing.assert_allclose(restored.coordinates, wavelength.coordinates)
    np.testing.assert_array_equal(restored.values, wavelength.values)


def test_psd_coordinate_conversion_validates_metadata_and_positive_values() -> None:
    height = Profile(np.arange(3.0), np.arange(3.0), kind="height")
    with pytest.raises(ValueError, match="tagged as psd"):
        psd_wavelength_to_frequency(height)
    psd = Profile(np.array([0.0, 1.0]), np.ones(2), coordinate_unit="um", kind="psd")
    with pytest.raises(ValueError, match="positive"):
        psd_wavelength_to_frequency(psd)


def test_crop_profile_preserves_metadata_and_inclusive_range() -> None:
    profile = Profile(np.arange(6.0), np.arange(6.0) ** 2, "height", "mm", "nm", "height", "source", "m", "m")
    result = crop_profile(profile, 1, 4)
    np.testing.assert_array_equal(result.coordinates, [1, 2, 3, 4])
    np.testing.assert_array_equal(result.values, [1, 4, 9, 16])
    assert result.name == "height_cropped"
    assert result.coordinate_unit == "mm"
    assert result.value_unit == "nm"
    assert result.kind == "height"
    assert result.source_kind == "source"


def test_crop_profile_validates_range_and_point_count() -> None:
    profile = Profile(np.arange(4.0), np.arange(4.0))
    with pytest.raises(ValueError, match="start"):
        crop_profile(profile, 3, 1)
    with pytest.raises(ValueError, match="at least two"):
        crop_profile(profile, 1, 1.5)


def test_remove_polynomial_profile_over_selected_range() -> None:
    x = np.linspace(-5, 5, 101)
    values = 2 + 3 * x - 0.5 * x**2 + 0.2 * np.sin(x)
    profile = Profile(x, values, "residual", "mm", "nm", "height")
    result = remove_polynomial_profile(profile, 2, -4, 4)
    mask = (x >= -4) & (x <= 4)
    coefficients = np.polyfit(x[mask], result.values[mask], 2)
    np.testing.assert_allclose(coefficients, 0.0, atol=1e-10)
    assert result.kind == "height"
    assert result.coordinate_unit == "mm"
    assert result.value_unit == "nm"


def test_remove_polynomial_profile_validates_order() -> None:
    profile = Profile(np.arange(3.0), np.arange(3.0))
    with pytest.raises(ValueError, match="requires"):
        remove_polynomial_profile(profile, 3)


def test_analysis_configuration_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "configuration" / "analysis.json"
    save_analysis_config(path, {"fit_p": "67", "fit_fix_p": True, "polynomial_orders": "1,3,5", "gaussian_sigma": "0.25"})
    loaded = load_analysis_config(path)
    assert loaded["fit_p"] == "67"
    assert loaded["fit_fix_p"] is True
    assert loaded["polynomial_orders"] == "1,3,5"
    assert loaded["gaussian_sigma"] == "0.25"
    assert not list(path.parent.glob("*.tmp"))


def test_height_slope_conversion_round_trip() -> None:
    x = np.linspace(-10, 10, 1001)
    height_values = 5 * np.sin(2 * np.pi * x / 10)
    height = Profile(x, height_values, "height", "mm", "nm", "height")
    slope = height_to_slope_profile(height)
    restored = slope_to_height_profile(slope)
    assert slope.value_unit == "µrad"
    assert slope.kind == "slope"
    assert restored.value_unit == "nm"
    assert restored.kind == "height"
    np.testing.assert_allclose(restored.values, height.values - np.mean(height.values), atol=2e-4)


def test_psd_identifies_sinusoid_and_strehl_is_finite() -> None:
    x = np.arange(1024) * 0.01
    profile = Profile(x, np.sin(2 * np.pi * 5 * x), coordinate_unit="mm", value_unit="nm", kind="height")
    psd = calculate_psd(profile)
    assert psd.kind == "psd"
    assert psd.source_kind == "height"
    peak = psd.coordinates[np.argmax(psd.values)]
    assert abs(peak - 5) < 0.1
    ratio, width = strehl_ratio(psd, 10, 3, 1)
    assert np.isfinite(ratio)
    assert width > 0


@pytest.mark.parametrize("sample_count", [100, 101])
def test_psd_preserves_all_samples_and_obeys_one_sided_parseval(sample_count: int) -> None:
    spacing = 0.125
    x = np.arange(sample_count) * spacing
    rng = np.random.default_rng(42)
    values = rng.normal(size=sample_count)
    profile = Profile(x, values, coordinate_unit="mm", value_unit="nm", kind="height")
    psd = calculate_psd(profile)
    assert psd.coordinates.size == sample_count // 2 + 1
    frequency_spacing = 1.0 / (sample_count * spacing)
    assert np.isclose(np.sum(psd.values) * frequency_spacing, np.mean((values - np.mean(values)) ** 2))


def test_psd_log_fit_returns_line_parameters() -> None:
    frequencies = np.logspace(-2, 2, 100)
    psd = Profile(frequencies, 3 * frequencies**-2, kind="psd")
    slope, intercept = psd_log_fit(psd)
    assert np.isclose(slope, -2)
    assert np.isclose(np.exp(intercept), 3)


def test_synthesis_hits_requested_error() -> None:
    profile = synthesize_profile("mirror", "height", 1e-6, -3, 500, 0.1, 1, 50, 0.1, "mm", "mm")
    assert np.isclose(rms_height(profile), 1e-6)
    psd = calculate_psd(profile)
    assert np.isfinite(psd_log_slope(psd))


def test_synthesis_assigns_selected_metadata_and_surface_units() -> None:
    profile = synthesize_profile("slope", "slope", 2.0, -2, 200, 0.1, 1, 20, 0.2, "mm", "µrad")
    assert profile.kind == "slope"
    assert profile.coordinate_unit == "mm"
    assert profile.value_unit == "µrad"
    assert np.isclose(rms_profile_values(profile), 2.0)
    surface = profile_to_surface(profile, 3, 5, "x")
    assert surface.x_unit == "mm"
    assert surface.y_unit == "mm"
    assert surface.z_unit == "µrad"


def test_strehl_is_unit_invariant_for_height_psd() -> None:
    x_mm = np.arange(1024) * 0.01
    values_nm = np.sin(2 * np.pi * 5 * x_mm)
    profile_nm = Profile(x_mm, values_nm, coordinate_unit="mm", value_unit="nm", kind="height")
    profile_mm = Profile(x_mm, values_nm * 1e-6, coordinate_unit="mm", value_unit="mm", kind="height")
    ratio_nm, _ = strehl_ratio(calculate_psd(profile_nm), 10, 3, 1)
    ratio_mm, _ = strehl_ratio(calculate_psd(profile_mm), 10, 3, 1)
    assert np.isclose(ratio_nm, ratio_mm)


def test_strehl_is_exponential_and_physically_bounded() -> None:
    x = np.arange(257) * 0.01
    low = Profile(x, 10 * np.sin(2 * np.pi * 5 * x), coordinate_unit="mm", value_unit="nm", kind="height")
    high = Profile(x, low.values * 1e6, coordinate_unit="mm", value_unit="nm", kind="height")
    low_ratio, _ = strehl_ratio(calculate_psd(low), 10, 3, 1)
    high_ratio, _ = strehl_ratio(calculate_psd(high), 10, 3, 1)
    assert 0.0 <= high_ratio < low_ratio <= 1.0


def test_strehl_rejects_slope_psd() -> None:
    profile = Profile(np.arange(128.0), np.ones(128), coordinate_unit="mm", value_unit="µrad", kind="slope")
    with pytest.raises(ValueError, match="height PSD"):
        strehl_ratio(calculate_psd(profile), 10, 3, 1)


def test_strehl_study_respects_profile_kind() -> None:
    x = np.linspace(-10, 10, 256)
    slope = Profile(x, np.sin(x), coordinate_unit="mm", value_unit="µrad", kind="slope")
    result = strehl_study(slope, "slope", 1, 2, 1, 10, 3, 1)
    assert result.kind == "strehl_study"
    assert result.coordinate_unit == "µrad"
    with pytest.raises(ValueError, match="matching error type"):
        strehl_study(slope, "height", 1, 2, 1, 10, 3, 1)


def test_profile_metadata_survives_text_round_trip(tmp_path: Path) -> None:
    profile = Profile(np.arange(5.0), np.arange(5.0), "slope", "mm", "µrad", "slope")
    path = tmp_path / "slope.txt"
    write_profile(profile, path)
    loaded = load_dataset(path)
    assert isinstance(loaded, Profile)
    assert loaded.kind == "slope"
    assert loaded.coordinate_unit == "mm"
    assert loaded.value_unit == "µrad"


def test_okona_height_export_converts_to_metres(tmp_path: Path) -> None:
    profile = Profile(np.array([-1.0, 0.0, 1.0]), np.array([2.0, 0.0, -2.0]), "height", "mm", "nm", "height")
    path = tmp_path / "height.txt"
    export_okona_height(profile, path)
    assert path.read_bytes().startswith(b"# # Position (m)\tHeight Error (m)\r\n")
    table = np.loadtxt(path)
    np.testing.assert_allclose(table[:, 0], [-1e-3, 0, 1e-3])
    np.testing.assert_allclose(table[:, 1], [2e-9, 0, -2e-9])


def test_okona_psd_export_uses_period_um_and_nm2_um(tmp_path: Path) -> None:
    height = Profile(np.arange(8.0), np.sin(2 * np.pi * np.arange(8.0) / 8), "height", "mm", "nm", "height")
    psd = calculate_psd(height)
    assert psd.kind == "psd"
    path = tmp_path / "psd.txt"
    export_okona_psd(psd, path)
    assert path.read_bytes().startswith(b"# # Wavelength (um)\tPSD (nm^2 * um)\r\n")
    table = np.loadtxt(path)
    expected_periods = 1e3 / psd.coordinates[1:]
    np.testing.assert_allclose(table[:, 0], expected_periods)
    np.testing.assert_allclose(table[:, 1], psd.values[1:] * 1e3)


def test_okona_export_rejects_wrong_profile_type(tmp_path: Path) -> None:
    slope = Profile(np.arange(3.0), np.arange(3.0), "slope", "mm", "µrad", "slope")
    with pytest.raises(ValueError, match="height"):
        export_okona_height(slope, tmp_path / "height.txt")
    with pytest.raises(ValueError, match="psd"):
        export_okona_psd(slope, tmp_path / "psd.txt")
