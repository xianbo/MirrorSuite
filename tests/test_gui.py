import numpy as np

from mirrorsuite.background import CancellationToken
from mirrorsuite.gui import MirrorSuiteApp, save_analysis_config_atomic, simulation_autozoom_limits
from mirrorsuite.simulation import RayMappingParameters
from mirrorsuite.surface import Profile, load_analysis_config, write_profile


def test_simulation_autozoom_includes_all_plotted_curve_centers() -> None:
    coordinates = np.linspace(-100, 100, 401)
    left = np.exp(-0.5 * ((coordinates + 40) / 2) ** 2)
    right = np.exp(-0.5 * ((coordinates - 50) / 3) ** 2)

    limits = simulation_autozoom_limits(coordinates, [left, right], [2, 3])

    assert limits is not None
    assert limits[0] <= -60
    assert limits[1] >= 80


def test_simulation_autozoom_ignores_empty_invalid_curves() -> None:
    coordinates = np.arange(5, dtype=float)

    assert simulation_autozoom_limits(coordinates, [np.zeros(5)], [1]) is None
    assert simulation_autozoom_limits(coordinates, [np.ones(5)], [float("nan")]) is None


def test_analysis_autosave_is_atomic_and_creates_parent(tmp_path) -> None:
    path = tmp_path / "configuration" / "analysis.json"

    save_analysis_config_atomic(path, {"profile_type": "height", "fit_p": "42"})

    assert load_analysis_config(path)["fit_p"] == "42"
    assert not path.with_name("analysis.json.tmp").exists()


def test_background_simulation_job_workflow() -> None:
    profile = Profile(np.linspace(-10, 10, 101), np.zeros(101), "flat", "mm", "nm", "height")
    parameters = RayMappingParameters(30, 0.5, 3, ray_count=5000)
    progress = []

    result = MirrorSuiteApp._calculate_simulation_job(CancellationToken(), progress.append, profile, "Ray mapping", parameters, "focus")

    assert result.method == "Ray mapping"
    assert progress == [0.05, 1.0]


def test_background_dataset_load_workflow(tmp_path) -> None:
    path = tmp_path / "profile.txt"
    write_profile(Profile(np.arange(4.0), np.arange(4.0), "height", "mm", "nm", "height"), path)
    progress = []

    datasets = MirrorSuiteApp._load_datasets_job(CancellationToken(), progress.append, str(path))

    assert len(datasets) == 1
    assert datasets[0].name == "height"
    assert datasets[0].coordinate_unit == "mm"
    assert progress == [0.05, 1.0]


def test_axis_scale_mask_filters_only_requested_nonpositive_values() -> None:
    x = np.array([-1.0, 0.0, 1.0, 2.0])
    y = np.array([1.0, 2.0, 0.0, 3.0])
    np.testing.assert_array_equal(MirrorSuiteApp._axis_scale_mask(x, y, False, False), [True, True, True, True])
    np.testing.assert_array_equal(MirrorSuiteApp._axis_scale_mask(x, y, True, False), [False, False, True, True])
    np.testing.assert_array_equal(MirrorSuiteApp._axis_scale_mask(x, y, False, True), [True, True, False, True])
    np.testing.assert_array_equal(MirrorSuiteApp._axis_scale_mask(x, y, True, True), [False, False, False, True])
