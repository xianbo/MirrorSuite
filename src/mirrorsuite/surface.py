import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

import h5py
import numpy as np
from numpy.typing import NDArray
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from PIL import Image
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.ndimage import gaussian_filter1d
from scipy.signal import detrend

FloatArray = NDArray[np.float64]
PathLike = Union[str, Path]
Dataset = Union["Profile", "Surface"]

ANALYSIS_CONFIG_DEFAULTS = {
    "profile_type": "profile",
    "profile_coordinate_unit": "",
    "profile_value_unit": "",
    "fit_p": "30",
    "fit_q": "0.5",
    "fit_theta": "3",
    "fit_fix_p": False,
    "fit_fix_q": False,
    "fit_fix_theta": False,
    "fit_range_min": "",
    "fit_range_max": "",
    "fit_xc_limit_mm": "2",
    "crop_range_min": "",
    "crop_range_max": "",
    "profile_pixel_size": "",
    "profile_value_scale": "1",
    "polynomial_orders": "1,2,3",
    "gaussian_sigma": "1",
}


def save_analysis_config(path: PathLike, values: dict) -> None:
    config = dict(ANALYSIS_CONFIG_DEFAULTS)
    config.update({key: values[key] for key in config if key in values})
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(json.dumps(config, indent=2))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_analysis_config(path: PathLike) -> dict:
    source = Path(path)
    if not source.exists():
        return dict(ANALYSIS_CONFIG_DEFAULTS)
    content = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError("Analysis configuration must be a JSON object")
    config = dict(ANALYSIS_CONFIG_DEFAULTS)
    for key in config:
        if key in content:
            config[key] = content[key]
    if config["profile_type"] not in ("height", "slope", "profile", "psd"):
        raise ValueError("Invalid profile type in analysis configuration")
    for key in ("fit_p", "fit_q", "fit_theta", "fit_xc_limit_mm", "gaussian_sigma"):
        if not np.isfinite(float(config[key])):
            raise ValueError(f"Invalid numeric value for {key}")
    return config

_LENGTH_FACTORS = {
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

_ANGLE_FACTORS = {
    "rad": 1.0,
    "mrad": 1e-3,
    "urad": 1e-6,
    "µrad": 1e-6,
    "μrad": 1e-6,
    "nrad": 1e-9,
}


@dataclass
class Profile:
    coordinates: FloatArray
    values: FloatArray
    name: str = "profile"
    coordinate_unit: str = ""
    value_unit: str = ""
    kind: str = "profile"
    source_kind: str = ""
    source_coordinate_unit: str = ""
    source_value_unit: str = ""

    def __post_init__(self) -> None:
        self.coordinates = np.asarray(self.coordinates, dtype=float)
        self.values = np.asarray(self.values, dtype=float)
        if self.coordinates.ndim != 1 or self.values.ndim != 1:
            raise ValueError("Profile coordinates and values must be one-dimensional")
        if self.coordinates.size != self.values.size or self.values.size < 2:
            raise ValueError("Profile coordinates and values must have equal length of at least two")
        if not np.all(np.isfinite(self.coordinates)) or not np.all(np.isfinite(self.values)):
            raise ValueError("Profile contains non-finite values")
        if np.any(np.diff(self.coordinates) <= 0):
            raise ValueError("Profile coordinates must be strictly increasing")


@dataclass
class Surface:
    x: FloatArray
    y: FloatArray
    z: FloatArray
    name: str = "surface"
    x_unit: str = ""
    y_unit: str = ""
    z_unit: str = ""

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=float)
        self.y = np.asarray(self.y, dtype=float)
        self.z = np.asarray(self.z, dtype=float)
        if self.x.ndim != 1 or self.y.ndim != 1 or self.z.ndim != 2:
            raise ValueError("Surface must contain one-dimensional axes and a two-dimensional matrix")
        if self.z.shape != (self.x.size, self.y.size):
            raise ValueError("Surface matrix shape must be (len(x), len(y))")
        if self.x.size < 2 or self.y.size < 2:
            raise ValueError("Surface axes must contain at least two points")
        if not np.all(np.isfinite(self.x)) or not np.all(np.isfinite(self.y)):
            raise ValueError("Surface axes contain non-finite values")
        if not np.any(np.isfinite(self.z)):
            raise ValueError("Surface contains no finite pixel values")
        if np.any(np.diff(self.x) <= 0) or np.any(np.diff(self.y) <= 0):
            raise ValueError("Surface axes must be strictly increasing")


@dataclass(frozen=True)
class ExcelColumn:
    sheet: str
    index: int
    letter: str
    label: str
    numeric_count: int

    @property
    def display_name(self) -> str:
        return f"{self.letter}: {self.label} ({self.numeric_count} values)"


def _ordered_profile(coordinates: FloatArray, values: FloatArray, name: str) -> Profile:
    order = np.argsort(coordinates)
    return Profile(coordinates[order], values[order], name)


def _ordered_surface(x: FloatArray, y: FloatArray, z: FloatArray, name: str) -> Surface:
    x_order = np.argsort(x)
    y_order = np.argsort(y)
    return Surface(x[x_order], y[y_order], z[np.ix_(x_order, y_order)], name)


def profile_from_pasted_data(
    x_values,
    values,
    name: str = "pasted_profile",
    coordinate_unit: str = "",
    value_unit: str = "",
    kind: str = "profile",
) -> Profile:
    x = np.asarray(x_values, dtype=float).reshape(-1)
    y = np.asarray(values, dtype=float).reshape(-1)
    if y.size < 2:
        raise ValueError("Paste at least two height/slope values")
    if x.size == 1:
        if not np.isfinite(x[0]) or x[0] <= 0:
            raise ValueError("Pixel size must be positive")
        x = (np.arange(y.size, dtype=float) - (y.size - 1) / 2.0) * x[0]
    elif x.size != y.size:
        raise ValueError("X must contain either one pixel size or one coordinate per value")
    order = np.argsort(x, kind="stable")
    x = x[order]
    y = y[order]
    unique_x, first, counts = np.unique(x, return_index=True, return_counts=True)
    if unique_x.size < 2:
        raise ValueError("Pasted X coordinates contain fewer than two unique values")
    if unique_x.size != x.size:
        y = np.add.reduceat(y, first) / counts
        x = unique_x
    return Profile(x, y, name or "pasted_profile", coordinate_unit.strip(), value_unit.strip(), kind)


def profile_from_pasted_table(
    rows,
    name: str = "pasted_profile",
    coordinate_unit: str = "",
    value_unit: str = "",
    kind: str = "profile",
) -> Profile:
    parsed = []
    for row in rows:
        if len(row) < 2:
            continue
        x_value, y_value = row[0], row[1]
        if y_value is None or str(y_value).strip() == "":
            continue
        parsed.append((x_value, float(y_value)))
    if len(parsed) < 2:
        raise ValueError("Paste at least two rows containing height/slope values")
    populated_x = [float(x) for x, _ in parsed if x is not None and str(x).strip() != ""]
    values = [value for _, value in parsed]
    if len(populated_x) == 1:
        return profile_from_pasted_data(populated_x, values, name, coordinate_unit, value_unit, kind)
    if len(populated_x) != len(parsed):
        raise ValueError("X must contain either one pixel size or one coordinate for every value")
    return profile_from_pasted_data(populated_x, values, name, coordinate_unit, value_unit, kind)


def surface_from_pasted_data(
    x_values,
    y_values,
    z_values,
    name: str = "pasted_surface",
    x_unit: str = "",
    y_unit: str = "",
    z_unit: str = "",
) -> Surface:
    x = np.asarray(x_values, dtype=float).reshape(-1)
    y = np.asarray(y_values, dtype=float).reshape(-1)
    z = np.asarray(z_values, dtype=float)
    if z.ndim != 2 or min(z.shape) < 2:
        raise ValueError("Paste a rectangular 2D data matrix with at least 2 × 2 values")
    if x.size == 1:
        if x[0] <= 0:
            raise ValueError("X pixel size must be positive")
        x = (np.arange(z.shape[0], dtype=float) - (z.shape[0] - 1) / 2.0) * x[0]
    if y.size == 1:
        if y[0] <= 0:
            raise ValueError("Y pixel size must be positive")
        y = (np.arange(z.shape[1], dtype=float) - (z.shape[1] - 1) / 2.0) * y[0]
    if x.size != z.shape[0] or y.size != z.shape[1]:
        raise ValueError("X count must match matrix rows and Y count must match matrix columns")
    surface = _ordered_surface(x, y, z, name or "pasted_surface")
    surface.x_unit = x_unit.strip()
    surface.y_unit = y_unit.strip()
    surface.z_unit = z_unit.strip()
    return surface


def _dataset_from_array(array: FloatArray, name: str) -> Dataset:
    data = np.asarray(array, dtype=float)
    if data.ndim != 2:
        raise ValueError("Data must be a two-dimensional table")
    data = data[~np.all(np.isnan(data), axis=1)]
    data = data[:, ~np.all(np.isnan(data), axis=0)]
    if data.shape[1] == 2 and np.all(np.isfinite(data)):
        return _ordered_profile(data[:, 0], data[:, 1], name)
    if data.shape[1] == 3 and np.all(np.isfinite(data)):
        x = np.unique(data[:, 0])
        y = np.unique(data[:, 1])
        if x.size * y.size != data.shape[0]:
            raise ValueError("XYZ data must contain one value for every x/y coordinate pair")
        z = np.full((x.size, y.size), np.nan)
        x_index = {value: index for index, value in enumerate(x)}
        y_index = {value: index for index, value in enumerate(y)}
        for x_value, y_value, z_value in data:
            location = (x_index[x_value], y_index[y_value])
            if np.isfinite(z[location]):
                raise ValueError("XYZ data contains a duplicate coordinate pair")
            z[location] = z_value
        return Surface(x, y, z, name)
    if data.shape[0] >= 3 and data.shape[1] >= 3:
        if np.isnan(data[0, 0]) or not np.all(np.isfinite(data[0, :])):
            x, y, z = data[1:, 0], data[0, 1:], data[1:, 1:]
        else:
            x, y, z = data[1:, 0], data[0, 1:], data[1:, 1:]
        if np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(np.isfinite(z)):
            return _ordered_surface(x, y, z, name)
    raise ValueError("Expected two-column profile, XYZ triples, or a coordinate-header matrix")


def _load_text_datasets(path: Path) -> List[Dataset]:
    lines = []
    metadata = {}
    with path.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped.startswith("# mirrorsuite: "):
                metadata = json.loads(stripped[len("# mirrorsuite: ") :])
            elif stripped and not stripped.startswith(("#", ";")):
                lines.append(line.rstrip("\r\n"))
    if not lines:
        raise ValueError("The selected file contains no numeric data")
    delimiter = "," if any("," in line for line in lines[:5]) else None
    rows: List[List[float]] = []
    for line in lines:
        fields = line.split(",") if delimiter else line.split()
        try:
            rows.append([float(field.strip()) if field.strip() else np.nan for field in fields])
        except ValueError:
            if not rows:
                continue
            raise ValueError(f"Non-numeric value found in {path.name}")
    width = max(len(row) for row in rows)
    table = np.full((len(rows), width), np.nan)
    for index, row in enumerate(rows):
        table[index, : len(row)] = row
    if table.shape[1] in (3, 4, 5) and np.all(np.isfinite(table)) and len(rows) > 0:
        first_line = lines[0].lower()
        if "image_position" in first_line or "ideal_intensity" in first_line or "with_error_intensity" in first_line:
            profiles = [
                _ordered_profile(table[:, 0], table[:, 1], f"{path.stem}_ideal"),
                _ordered_profile(table[:, 0], table[:, 2], f"{path.stem}_with_error"),
            ]
            if table.shape[1] >= 4:
                profiles.append(_ordered_profile(table[:, 0], table[:, 3], f"{path.stem}_with_misalignment"))
            if table.shape[1] == 5:
                profiles.append(
                    _ordered_profile(table[:, 0], table[:, 4], f"{path.stem}_with_misalignment_and_error"),
                )
            return profiles
    dataset = _dataset_from_array(table, path.stem)
    if metadata:
        dataset.name = str(metadata.get("name", dataset.name))
        if isinstance(dataset, Profile):
            dataset.kind = str(metadata.get("kind", dataset.kind))
            dataset.coordinate_unit = str(metadata.get("coordinate_unit", ""))
            dataset.value_unit = str(metadata.get("value_unit", ""))
            dataset.source_kind = str(metadata.get("source_kind", ""))
            dataset.source_coordinate_unit = str(metadata.get("source_coordinate_unit", ""))
            dataset.source_value_unit = str(metadata.get("source_value_unit", ""))
        else:
            dataset.x_unit = str(metadata.get("x_unit", ""))
            dataset.y_unit = str(metadata.get("y_unit", ""))
            dataset.z_unit = str(metadata.get("z_unit", ""))
    return [dataset]


def _load_text_dataset(path: Path) -> Dataset:
    return _load_text_datasets(path)[0]


def _load_hdf_dataset(path: Path) -> Dataset:
    arrays: Dict[str, FloatArray] = {}
    attributes = {}
    with h5py.File(path, "r") as stream:
        attributes[""] = dict(stream.attrs)
        def collect(name: str, item) -> None:
            if isinstance(item, h5py.Dataset) and np.issubdtype(item.dtype, np.number):
                arrays[name.lower()] = np.asarray(item, dtype=float)
                attributes[name.lower()] = dict(item.attrs)
        stream.visititems(collect)
    if not arrays:
        raise ValueError("The HDF file contains no numeric datasets")

    def find(names, dimensions=None):
        for path_name, value in arrays.items():
            leaf = path_name.rsplit("/", 1)[-1]
            if leaf in names and (dimensions is None or value.ndim in dimensions):
                return value
        return None

    def attribute(name: str, dataset_names=(), aliases=()):
        keys = (name,) + tuple(aliases)
        for location in ("",) + tuple(dataset_names):
            for key in keys:
                if key in attributes.get(location, {}):
                    value = attributes[location][key]
                    if isinstance(value, bytes):
                        value = value.decode("utf-8")
                    return str(value)
        return ""

    def paths_for(names):
        return tuple(path_name for path_name in arrays if path_name.rsplit("/", 1)[-1] in names)

    x = find(("x", "x_coordinates", "xcoords"), (1,))
    y = find(("y", "y_coordinates", "ycoords"), (1,))
    z = find(("z", "surface", "height", "heights"), (2,))
    if x is not None and y is not None and z is not None:
        if z.shape == (x.size, y.size):
            pass
        elif z.shape == (y.size, x.size):
            z = z.T
        else:
            raise ValueError("HDF surface matrix shape does not match its x and y axes")
        surface = _ordered_surface(x, y, z, attribute("name") or path.stem)
        surface.x_unit = attribute("x_unit", paths_for(("x", "x_coordinates", "xcoords")), ("unit", "units"))
        surface.y_unit = attribute("y_unit", paths_for(("y", "y_coordinates", "ycoords")), ("unit", "units"))
        surface.z_unit = attribute("z_unit", paths_for(("z", "surface", "height", "heights")), ("unit", "units"))
        return surface
    coordinates = find(("coordinates", "coordinate", "coords", "position", "positions", "x"), (1,))
    values = find(("values", "value", "profile", "height", "heights", "z", "y"), (1,))
    if coordinates is not None and values is not None and coordinates is not values:
        return _ordered_profile(coordinates, values, path.stem)
    candidates = [value for value in arrays.values() if value.ndim == 2]
    if len(candidates) == 1:
        return _dataset_from_array(candidates[0], path.stem)
    names = ", ".join(sorted(arrays))
    raise ValueError(f"Could not identify coordinates and values in HDF datasets: {names}")


def _load_hdf_datasets(path: Path) -> List[Dataset]:
    with h5py.File(path, "r") as stream:
        required = ("coordinates_um", "ideal_intensity", "with_error_intensity")
        if all(name in stream for name in required):
            coordinates = np.asarray(stream["coordinates_um"], dtype=float)
            ideal = np.asarray(stream["ideal_intensity"], dtype=float)
            with_error = np.asarray(stream["with_error_intensity"], dtype=float)
            profiles = [
                Profile(coordinates, ideal, f"{path.stem}_ideal", "µm", "normalized intensity"),
                Profile(coordinates, with_error, f"{path.stem}_with_error", "µm", "normalized intensity"),
            ]
            if "with_misalignment_intensity" in stream:
                profiles.append(Profile(coordinates, np.asarray(stream["with_misalignment_intensity"], dtype=float), f"{path.stem}_with_misalignment", "µm", "normalized intensity"))
            if "with_misalignment_and_error_intensity" in stream:
                profiles.append(
                    Profile(coordinates, np.asarray(stream["with_misalignment_and_error_intensity"], dtype=float), f"{path.stem}_with_misalignment_and_error", "µm", "normalized intensity"),
                )
            return profiles
    return [_load_hdf_dataset(path)]


def _load_tiff_surface(path: Path) -> Surface:
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("Multi-frame TIFF files are not supported; select a single 2D image")
        array = np.asarray(image)
    if array.ndim == 3:
        if array.shape[2] in (3, 4):
            raise ValueError("Color TIFF files are not supported; convert the image to grayscale first")
        array = np.squeeze(array)
    if array.ndim != 2:
        raise ValueError("TIFF data must be a single 2D grayscale image")
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError("TIFF image pixels must be numeric")
    z = np.asarray(array, dtype=float)
    x = np.arange(z.shape[0], dtype=float)
    y = np.arange(z.shape[1], dtype=float)
    return Surface(x, y, z, path.stem, "pixel", "pixel", "pixel value")


def _safe_name(value: object, fallback: str) -> str:
    text = str(value).strip() if value is not None else ""
    return " ".join(text.split()) or fallback


def inspect_excel_columns(path: PathLike) -> Dict[str, List[ExcelColumn]]:
    source = Path(path)
    workbook = load_workbook(source, read_only=True, data_only=True)
    result: Dict[str, List[ExcelColumn]] = {}
    try:
        for worksheet in workbook.worksheets:
            rows = list(worksheet.iter_rows(values_only=True))
            columns = []
            for index in range(worksheet.max_column):
                values = [row[index] if index < len(row) else None for row in rows]
                numeric_rows = [row for row, value in enumerate(values) if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)]
                if len(numeric_rows) < 2:
                    continue
                first = numeric_rows[0]
                header = next((values[row] for row in range(first - 1, -1, -1) if isinstance(values[row], str) and values[row].strip()), None)
                columns.append(ExcelColumn(worksheet.title, index, get_column_letter(index + 1), _safe_name(header, f"Column {index + 1}"), len(numeric_rows)))
            if columns:
                result[worksheet.title] = columns
    finally:
        workbook.close()
    return result


def load_excel_profile(
    path: PathLike,
    sheet: str,
    coordinate_column: int,
    value_column: int,
    coordinate_factor: float = 1.0,
    value_factor: float = 1.0,
    coordinate_unit: str = "",
    value_unit: str = "",
    name: str = "",
) -> Profile:
    if not np.isfinite(coordinate_factor) or not np.isfinite(value_factor):
        raise ValueError("Conversion factors must be finite numbers")
    source = Path(path)
    workbook = load_workbook(source, read_only=True, data_only=True)
    try:
        if sheet not in workbook.sheetnames:
            raise ValueError(f"Worksheet '{sheet}' was not found")
        worksheet = workbook[sheet]
        coordinates = []
        values = []
        for row in worksheet.iter_rows(values_only=True):
            x_value = row[coordinate_column] if coordinate_column < len(row) else None
            y_value = row[value_column] if value_column < len(row) else None
            if all(isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value) for value in (x_value, y_value)):
                coordinates.append(float(x_value) * coordinate_factor)
                values.append(float(y_value) * value_factor)
    finally:
        workbook.close()
    if len(coordinates) < 2:
        raise ValueError("The selected columns contain fewer than two paired numeric rows")
    profile_name = name.strip() or f"{source.stem}_{sheet}_{get_column_letter(value_column + 1)}_vs_{get_column_letter(coordinate_column + 1)}"
    profile = _ordered_profile(np.asarray(coordinates), np.asarray(values), profile_name)
    profile.coordinate_unit = coordinate_unit.strip()
    profile.value_unit = value_unit.strip()
    return profile


def _excel_profile_columns(worksheet, path: Path) -> List[Profile]:
    rows = list(worksheet.iter_rows(values_only=True))
    if not rows:
        return []
    width = max(len(row) for row in rows)
    columns = [[row[index] if index < len(row) else None for row in rows] for index in range(width)]
    numeric_counts = [sum(isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value) for value in column) for column in columns]
    blocks = []
    start = None
    for index, count in enumerate(numeric_counts + [0]):
        if count >= 2 and start is None:
            start = index
        elif count < 2 and start is not None:
            if index - start >= 2:
                blocks.append((start, index))
            start = None
    profiles = []
    for x_index, block_end in blocks:
        numeric_x = [row for row, value in enumerate(columns[x_index]) if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)]
        first = numeric_x[0]
        for value_index in range(x_index + 1, block_end):
            numeric_pairs = [
                row for row in numeric_x
                if isinstance(columns[value_index][row], (int, float))
                and not isinstance(columns[value_index][row], bool)
                and np.isfinite(columns[value_index][row])
            ]
            if len(numeric_pairs) < max(2, int(len(numeric_x) * 0.9)):
                if value_index > x_index + 1:
                    break
                continue
            coordinates = np.asarray([columns[x_index][row] for row in numeric_pairs], dtype=float)
            values = np.asarray([columns[value_index][row] for row in numeric_pairs], dtype=float)
            if np.unique(coordinates).size != coordinates.size:
                continue
            x_header = columns[x_index][first - 1] if first else None
            value_header = columns[value_index][first - 1] if first else None
            label = _safe_name(value_header, f"column_{value_index + 1}")
            coordinate_label = _safe_name(x_header, f"column_{x_index + 1}")
            name = f"{path.stem}_{worksheet.title}_{label}_vs_{coordinate_label}"
            profiles.append(_ordered_profile(coordinates, values, name))
    unique = {}
    for profile in profiles:
        key = (profile.coordinates.tobytes(), profile.values.tobytes())
        unique.setdefault(key, profile)
    return list(unique.values())


def _load_excel_datasets(path: Path) -> List[Dataset]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    errors = []
    datasets: List[Dataset] = []
    try:
        for worksheet in workbook.worksheets:
            rows = list(worksheet.iter_rows(values_only=True))
            if not rows:
                continue
            width = max(len(row) for row in rows)
            table = np.full((len(rows), width), np.nan)
            for row_index, row in enumerate(rows):
                for column_index, value in enumerate(row):
                    if value is None or value == "":
                        continue
                    try:
                        table[row_index, column_index] = float(value)
                    except (TypeError, ValueError):
                        if row_index > 0:
                            errors.append(f"{worksheet.title}: non-numeric cell")
            profiles = _excel_profile_columns(worksheet, path) if width > 3 else []
            if profiles:
                datasets.extend(profiles)
            else:
                try:
                    datasets.append(_dataset_from_array(table, f"{path.stem}_{worksheet.title}"))
                except ValueError as error:
                    errors.append(f"{worksheet.title}: {error}")
    finally:
        workbook.close()
    if datasets:
        return datasets
    detail = "; ".join(errors) if errors else "no populated worksheets"
    raise ValueError(f"Could not identify profile or surface data in workbook: {detail}")


def load_datasets(path: PathLike) -> List[Dataset]:
    source = Path(path)
    if source.suffix.lower() == ".xlsx":
        return _load_excel_datasets(source)
    if source.suffix.lower() in (".h5", ".hdf5", ".hdf"):
        return _load_hdf_datasets(source)
    if source.suffix.lower() in (".csv", ".txt", ".dat", ".tsv"):
        return _load_text_datasets(source)
    if source.suffix.lower() in (".tif", ".tiff"):
        return [_load_tiff_surface(source)]
    return [load_dataset(source)]


def load_dataset(path: PathLike) -> Dataset:
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix in (".h5", ".hdf5", ".hdf"):
        return _load_hdf_dataset(source)
    if suffix == ".xlsx":
        return _load_excel_datasets(source)[0]
    if suffix in (".csv", ".txt", ".dat", ".tsv"):
        return _load_text_dataset(source)
    if suffix in (".tif", ".tiff"):
        return _load_tiff_surface(source)
    raise ValueError("Supported file types are CSV, TXT, DAT, TSV, XLSX, H5, HDF5, HDF, TIF, and TIFF")


def read_surface(path: PathLike) -> Surface:
    source = Path(path)
    rows = []
    metadata = {}
    with source.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped.startswith("# mirrorsuite: "):
                metadata = json.loads(stripped[len("# mirrorsuite: ") :])
            elif stripped and not stripped.startswith(("#", ";")):
                rows.append([float(value) for value in stripped.replace(",", " ").split()])
    if not rows or len(rows[0]) < 2:
        raise ValueError("The first row must contain nx and ny")
    nx, ny = int(rows[0][0]), int(rows[0][1])
    if nx < 2 or ny < 2:
        raise ValueError("nx and ny must both be at least two")
    values = [value for row in rows[1:] for value in row]
    required = ny + nx * (ny + 1)
    if len(values) < required:
        raise ValueError(f"Surface file has {len(values)} values after its header; expected {required}")
    y = np.asarray(values[:ny], dtype=float)
    table = np.asarray(values[ny:required], dtype=float).reshape(nx, ny + 1)
    return Surface(
        table[:, 0],
        y,
        table[:, 1:],
        str(metadata.get("name", source.stem)),
        str(metadata.get("x_unit", "")),
        str(metadata.get("y_unit", "")),
        str(metadata.get("z_unit", "")),
    )


def read_surface_legacy(path: PathLike) -> Surface:
    source = Path(path)
    rows = []
    with source.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            values = line.strip().replace(",", " ").split()
            if values:
                rows.append([float(value) for value in values])
    if not rows or len(rows[0]) < 2:
        raise ValueError("The first row must contain nx and ny")
    nx, ny = int(rows[0][0]), int(rows[0][1])
    y_rows = int(np.ceil(ny / 5.0))
    y = np.asarray([value for row in rows[1 : 1 + y_rows] for value in row][:ny])
    data_rows = rows[1 + y_rows :]
    if len(data_rows) < nx * ny:
        raise ValueError("Legacy surface file does not contain enough data rows")
    x = np.empty(nx)
    z = np.empty((nx, ny))
    for index in range(nx):
        block = data_rows[index * ny : (index + 1) * ny]
        if len(block[0]) < 2:
            raise ValueError("The first row of each legacy data block needs two values")
        x[index] = block[0][0]
        z[index, 0] = block[0][1]
        for column in range(1, ny):
            z[index, column] = block[column][0]
    return Surface(x, y, z, source.stem)


def write_surface(surface: Surface, path: PathLike) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        stream.write(f"{surface.x.size} {surface.y.size}\n")
        metadata = json.dumps({
            "name": surface.name,
            "x_unit": surface.x_unit,
            "y_unit": surface.y_unit,
            "z_unit": surface.z_unit,
        }, ensure_ascii=False)
        stream.write(f"# mirrorsuite: {metadata}\n")
        stream.write(" ".join(f"{value:.9g}" for value in surface.y) + "\n")
        for x_value, row in zip(surface.x, surface.z):
            stream.write(f"{x_value:.9g} " + " ".join(f"{value:.9e}" for value in row) + "\n")


def write_profile(profile: Profile, path: PathLike) -> None:
    metadata = json.dumps({
        "name": profile.name,
        "kind": profile.kind,
        "coordinate_unit": profile.coordinate_unit,
        "value_unit": profile.value_unit,
        "source_kind": profile.source_kind,
        "source_coordinate_unit": profile.source_coordinate_unit,
        "source_value_unit": profile.source_value_unit,
    }, ensure_ascii=False)
    np.savetxt(path, np.column_stack((profile.coordinates, profile.values)), fmt="%.9e", header=f"mirrorsuite: {metadata}", encoding="utf-8")


def export_okona_height(profile: Profile, path: PathLike) -> None:
    if profile.kind != "height":
        raise ValueError("OKONA height export requires a profile tagged as height")
    coordinate_factor = _conversion_factor(profile.coordinate_unit, _LENGTH_FACTORS, "coordinate")
    height_factor = _conversion_factor(profile.value_unit, _LENGTH_FACTORS, "height")
    coordinates_m = profile.coordinates * coordinate_factor
    heights_m = profile.values * height_factor
    destination = Path(path)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        stream.write("# # Position (m)\tHeight Error (m)\r\n")
        for coordinate, height in zip(coordinates_m, heights_m):
            stream.write(f"{coordinate:.9e}\t{height:.9e}\r\n")


def export_okona_psd(profile: Profile, path: PathLike) -> None:
    if profile.kind != "psd":
        raise ValueError("OKONA PSD export requires a profile tagged as psd")
    if profile.source_kind != "height":
        raise ValueError("OKONA PSD export requires a PSD calculated from a height profile")
    coordinate_factor = _conversion_factor(profile.source_coordinate_unit, _LENGTH_FACTORS, "source coordinate")
    height_factor = _conversion_factor(profile.source_value_unit, _LENGTH_FACTORS, "source height")
    valid = (profile.coordinates > 0) & np.isfinite(profile.coordinates) & np.isfinite(profile.values)
    if np.count_nonzero(valid) < 1:
        raise ValueError("PSD contains no positive spatial frequencies")
    frequencies = profile.coordinates[valid]
    wavelengths_um = coordinate_factor * 1e6 / frequencies
    psd_nm2_um = profile.values[valid] * (height_factor / 1e-9) ** 2 * (coordinate_factor / 1e-6)
    order = np.argsort(wavelengths_um)[::-1]
    destination = Path(path)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        stream.write("# # Wavelength (um)\tPSD (nm^2 * um)\r\n")
        for wavelength, psd_value in zip(wavelengths_um[order], psd_nm2_um[order]):
            stream.write(f"{wavelength:.9e}\t{psd_value:.9e}\r\n")


def extract_profiles(surface: Surface, x_location: float, y_location: float) -> Tuple[Profile, Profile]:
    x_index = int(np.abs(surface.x - x_location).argmin())
    y_index = int(np.abs(surface.y - y_location).argmin())
    x_values = surface.z[:, y_index]
    y_values = surface.z[x_index, :]
    x_valid = np.isfinite(x_values)
    y_valid = np.isfinite(y_values)
    if np.count_nonzero(x_valid) < 2 or np.count_nonzero(y_valid) < 2:
        raise ValueError("Selected surface cuts need at least two finite pixels in each direction")
    along_x = Profile(surface.x[x_valid].copy(), x_values[x_valid].copy(), f"{surface.name}_x", surface.x_unit, surface.z_unit)
    along_y = Profile(surface.y[y_valid].copy(), y_values[y_valid].copy(), f"{surface.name}_y", surface.y_unit, surface.z_unit)
    return along_x, along_y


def _nan_segment_trapezoid(values: FloatArray, coordinates: FloatArray, axis: int) -> FloatArray:
    moved = np.moveaxis(np.asarray(values, dtype=float), axis, 0)
    valid_pairs = np.isfinite(moved[:-1]) & np.isfinite(moved[1:])
    widths = np.diff(coordinates).reshape((-1,) + (1,) * (moved.ndim - 1))
    contributions = np.where(valid_pairs, 0.5 * (moved[:-1] + moved[1:]) * widths, 0.0)
    pair_counts = np.sum(valid_pairs, axis=0)
    integrated = np.sum(contributions, axis=0)
    return np.where(pair_counts > 0, integrated, np.nan)


def integrate_surface(surface: Surface, axis: str, compatibility: str = "physical") -> Profile:
    if compatibility not in ("physical", "igor_source"):
        raise ValueError("compatibility must be 'physical' or 'igor_source'")
    if axis == "x":
        coordinate_unit = surface.y_unit
        value_unit = _product_unit(surface.z_unit, surface.x_unit)
        if compatibility == "igor_source":
            values = np.sum(surface.z, axis=0) * (surface.x[-1] - surface.x[0])
            return Profile(surface.y.copy(), values, f"{surface.name}_integral_x", coordinate_unit, value_unit)
        values = _nan_segment_trapezoid(surface.z, surface.x, axis=0) if not np.all(np.isfinite(surface.z)) else trapezoid(surface.z, surface.x, axis=0)
        valid = np.isfinite(values)
        if np.count_nonzero(valid) < 2:
            raise ValueError("Integrated surface needs at least two finite output values")
        return Profile(surface.y[valid].copy(), values[valid], f"{surface.name}_integral_x", coordinate_unit, value_unit)
    if axis == "y":
        coordinate_unit = surface.x_unit
        value_unit = _product_unit(surface.z_unit, surface.y_unit)
        if compatibility == "igor_source":
            values = np.sum(surface.z, axis=1) * (surface.y[-1] - surface.y[0])
            return Profile(surface.x.copy(), values, f"{surface.name}_integral_y", coordinate_unit, value_unit)
        values = _nan_segment_trapezoid(surface.z, surface.y, axis=1) if not np.all(np.isfinite(surface.z)) else trapezoid(surface.z, surface.y, axis=1)
        valid = np.isfinite(values)
        if np.count_nonzero(valid) < 2:
            raise ValueError("Integrated surface needs at least two finite output values")
        return Profile(surface.x[valid].copy(), values[valid], f"{surface.name}_integral_y", coordinate_unit, value_unit)
    raise ValueError("axis must be 'x' or 'y'")


def rms_height(profile: Profile, remove_linear: bool = False) -> float:
    values = detrend(profile.values) if remove_linear else profile.values
    return float(np.sqrt(np.mean(values**2)))


def rms_profile_values(profile: Profile, remove_mean: bool = False) -> float:
    values = profile.values - np.mean(profile.values) if remove_mean else profile.values
    return float(np.sqrt(np.mean(values**2)))


def rms_slope(profile: Profile, remove_linear: bool = False) -> float:
    values = detrend(profile.values) if remove_linear else profile.values - np.mean(profile.values)
    slope = np.gradient(values, profile.coordinates, edge_order=2 if values.size >= 3 else 1)
    return float(np.sqrt(np.mean(slope**2)))


def gaussian_smooth_profile(profile: Profile, sigma: float) -> Profile:
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Gaussian sigma must be a positive finite value")
    spacings = np.diff(profile.coordinates)
    spacing = float(np.mean(spacings))
    if not np.allclose(spacings, spacing, rtol=1e-6, atol=np.finfo(float).eps * max(1.0, abs(spacing))):
        raise ValueError("Gaussian smoothing requires uniformly spaced coordinates; resample the profile first")
    values = gaussian_filter1d(profile.values, sigma / spacing, mode="reflect", truncate=4.0)
    return Profile(
        profile.coordinates.copy(),
        values,
        f"{profile.name}_gaussian_{sigma:g}",
        profile.coordinate_unit,
        profile.value_unit,
        profile.kind,
        profile.source_kind,
        profile.source_coordinate_unit,
        profile.source_value_unit,
    )


def resample_uniform_profile(profile: Profile) -> Profile:
    coordinates = np.linspace(profile.coordinates[0], profile.coordinates[-1], profile.coordinates.size)
    values = np.interp(coordinates, profile.coordinates, profile.values)
    return Profile(
        coordinates,
        values,
        f"{profile.name}_uniform",
        profile.coordinate_unit,
        profile.value_unit,
        profile.kind,
        profile.source_kind,
        profile.source_coordinate_unit,
        profile.source_value_unit,
    )


def assign_profile_pixel_size(profile: Profile, pixel_size: float) -> Profile:
    spacing = float(pixel_size)
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Pixel size must be a positive finite value")
    current_spacings = np.diff(profile.coordinates)
    mean_spacing = float(np.mean(current_spacings))
    if not np.allclose(current_spacings, mean_spacing, rtol=1e-6, atol=np.finfo(float).eps * max(1.0, abs(mean_spacing))):
        raise ValueError("Pixel-size assignment requires uniform coordinates; resample the profile first")
    coordinates = profile.coordinates[0] + np.arange(profile.coordinates.size, dtype=float) * spacing
    return Profile(coordinates, profile.values.copy(), f"{profile.name}_pixel_{spacing:g}", profile.coordinate_unit, profile.value_unit, profile.kind, profile.source_kind, profile.source_coordinate_unit, profile.source_value_unit)


def centralize_profile_coordinates(profile: Profile) -> Profile:
    midpoint = 0.5 * (profile.coordinates[0] + profile.coordinates[-1])
    return Profile(profile.coordinates - midpoint, profile.values.copy(), f"{profile.name}_centered", profile.coordinate_unit, profile.value_unit, profile.kind, profile.source_kind, profile.source_coordinate_unit, profile.source_value_unit)


def scale_profile_values(profile: Profile, factor: float) -> Profile:
    scale = float(factor)
    if not np.isfinite(scale):
        raise ValueError("Value scale factor must be finite")
    return Profile(
        profile.coordinates.copy(),
        profile.values * scale,
        f"{profile.name}_scaled_{scale:g}",
        profile.coordinate_unit,
        profile.value_unit,
        profile.kind,
        profile.source_kind,
        profile.source_coordinate_unit,
        profile.source_value_unit,
    )


def psd_wavelength_to_frequency(profile: Profile) -> Profile:
    if profile.kind != "psd":
        raise ValueError("Wavelength-to-frequency conversion requires a profile tagged as psd")
    unit = profile.coordinate_unit.strip().lower()
    if unit not in _LENGTH_FACTORS:
        raise ValueError("PSD wavelength coordinate unit must be a supported length unit")
    if np.any(profile.coordinates <= 0):
        raise ValueError("PSD wavelengths must be positive")
    frequencies = 1.0 / profile.coordinates
    order = np.argsort(frequencies)
    return Profile(
        frequencies[order],
        profile.values[order].copy(),
        f"{profile.name}_frequency",
        f"{profile.coordinate_unit}^-1",
        profile.value_unit,
        "psd",
        profile.source_kind,
        profile.source_coordinate_unit,
        profile.source_value_unit,
    )


def psd_frequency_to_wavelength(profile: Profile) -> Profile:
    if profile.kind != "psd":
        raise ValueError("Frequency-to-wavelength conversion requires a profile tagged as psd")
    unit = profile.coordinate_unit.strip().lower().replace(" ", "")
    inverse_suffixes = ("^-1", "-1")
    base_unit = next((unit[: -len(suffix)] for suffix in inverse_suffixes if unit.endswith(suffix)), "")
    if base_unit not in _LENGTH_FACTORS:
        raise ValueError("PSD frequency coordinate unit must use a supported inverse length, for example um^-1")
    if np.any(profile.coordinates <= 0):
        raise ValueError("PSD spatial frequencies must be positive")
    wavelengths = 1.0 / profile.coordinates
    order = np.argsort(wavelengths)
    display_base = profile.coordinate_unit.strip()
    for suffix in inverse_suffixes:
        if display_base.lower().replace(" ", "").endswith(suffix):
            display_base = display_base[: -len(suffix)]
            break
    return Profile(
        wavelengths[order],
        profile.values[order].copy(),
        f"{profile.name}_wavelength",
        display_base,
        profile.value_unit,
        "psd",
        profile.source_kind,
        profile.source_coordinate_unit,
        profile.source_value_unit,
    )


def crop_profile(profile: Profile, range_min: float, range_max: float) -> Profile:
    low = float(range_min)
    high = float(range_max)
    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError("Crop range values must be finite")
    if low >= high:
        raise ValueError("Crop range start must be smaller than its end")
    mask = (profile.coordinates >= low) & (profile.coordinates <= high)
    if np.count_nonzero(mask) < 2:
        raise ValueError("Crop range must contain at least two profile points")
    return Profile(
        profile.coordinates[mask].copy(),
        profile.values[mask].copy(),
        f"{profile.name}_cropped",
        profile.coordinate_unit,
        profile.value_unit,
        profile.kind,
        profile.source_kind,
        profile.source_coordinate_unit,
        profile.source_value_unit,
    )


def remove_polynomial_profile(
    profile: Profile,
    order: int,
    range_min: float = None,
    range_max: float = None,
) -> Profile:
    if not isinstance(order, (int, np.integer)) or order < 0:
        raise ValueError("Polynomial order must be a nonnegative integer")
    low = profile.coordinates[0] if range_min is None else float(range_min)
    high = profile.coordinates[-1] if range_max is None else float(range_max)
    if low >= high:
        raise ValueError("Polynomial removal range start must be below its end")
    mask = (profile.coordinates >= low) & (profile.coordinates <= high)
    if np.count_nonzero(mask) <= order:
        raise ValueError(f"Polynomial order {order} requires at least {order + 1} samples")
    center = (low + high) / 2.0
    scale = (high - low) / 2.0
    normalized_fit = (profile.coordinates[mask] - center) / scale
    coefficients = np.polyfit(normalized_fit, profile.values[mask], order)
    fitted = np.polyval(coefficients, (profile.coordinates - center) / scale)
    return Profile(
        profile.coordinates.copy(),
        profile.values - fitted,
        f"{profile.name}_poly{order}_removed",
        profile.coordinate_unit,
        profile.value_unit,
        profile.kind,
        profile.source_kind,
        profile.source_coordinate_unit,
        profile.source_value_unit,
    )


def _conversion_factor(unit: str, factors: Dict[str, float], quantity: str) -> float:
    normalized = unit.strip().lower()
    if normalized not in factors:
        raise ValueError(f"Unsupported or missing {quantity} unit: {unit or '(blank)'}")
    return factors[normalized]


def height_to_slope_profile(
    profile: Profile,
    coordinate_unit: str = "",
    height_unit: str = "",
    output_unit: str = "µrad",
) -> Profile:
    x_unit = coordinate_unit.strip() or profile.coordinate_unit
    z_unit = height_unit.strip() or profile.value_unit
    coordinates_m = profile.coordinates * _conversion_factor(x_unit, _LENGTH_FACTORS, "coordinate")
    heights_m = profile.values * _conversion_factor(z_unit, _LENGTH_FACTORS, "height")
    slopes_rad = np.gradient(heights_m, coordinates_m, edge_order=2 if heights_m.size >= 3 else 1)
    slopes = slopes_rad / _conversion_factor(output_unit, _ANGLE_FACTORS, "slope")
    return Profile(profile.coordinates.copy(), slopes, f"{profile.name}_slope", x_unit, output_unit, "slope")


def slope_to_height_profile(
    profile: Profile,
    coordinate_unit: str = "",
    slope_unit: str = "",
    output_unit: str = "nm",
) -> Profile:
    x_unit = coordinate_unit.strip() or profile.coordinate_unit
    angle_unit = slope_unit.strip() or profile.value_unit
    coordinates_m = profile.coordinates * _conversion_factor(x_unit, _LENGTH_FACTORS, "coordinate")
    slopes_rad = profile.values * _conversion_factor(angle_unit, _ANGLE_FACTORS, "slope")
    heights_m = cumulative_trapezoid(slopes_rad, coordinates_m, initial=0.0)
    heights_m -= np.mean(heights_m)
    heights = heights_m / _conversion_factor(output_unit, _LENGTH_FACTORS, "height")
    return Profile(profile.coordinates.copy(), heights, f"{profile.name}_height", x_unit, output_unit, "height")


def surface_statistics(surface: Surface) -> dict:
    x_factor = _LENGTH_FACTORS.get(surface.x_unit.strip().lower())
    y_factor = _LENGTH_FACTORS.get(surface.y_unit.strip().lower())
    z_factor = _LENGTH_FACTORS.get(surface.z_unit.strip().lower())
    x_scale = z_factor / x_factor if z_factor is not None and x_factor is not None else 1.0
    y_scale = z_factor / y_factor if z_factor is not None and y_factor is not None else 1.0
    x_slopes = []
    for index in range(surface.y.size):
        values = surface.z[:, index]
        valid = np.isfinite(values)
        if np.count_nonzero(valid) >= 2:
            x_slopes.append(rms_slope(Profile(surface.x[valid], values[valid])) * x_scale)
    y_slopes = []
    for index in range(surface.x.size):
        values = surface.z[index, :]
        valid = np.isfinite(values)
        if np.count_nonzero(valid) >= 2:
            y_slopes.append(rms_slope(Profile(surface.y[valid], values[valid])) * y_scale)
    if not x_slopes or not y_slopes:
        raise ValueError("Surface needs finite data along both axes for slope statistics")
    x_slope_unit = "rad" if z_factor is not None and x_factor is not None else _ratio_unit(surface.z_unit, surface.x_unit)
    y_slope_unit = "rad" if z_factor is not None and y_factor is not None else _ratio_unit(surface.z_unit, surface.y_unit)
    return {
        "rms_height": float(np.std(surface.z[np.isfinite(surface.z)])),
        "rms_slope_x": float(np.mean(x_slopes)),
        "rms_slope_y": float(np.mean(y_slopes)),
        "rms_height_unit": surface.z_unit,
        "rms_slope_x_unit": x_slope_unit,
        "rms_slope_y_unit": y_slope_unit,
    }


def _ratio_unit(numerator: str, denominator: str) -> str:
    if numerator and denominator:
        return f"{numerator}/{denominator}"
    return ""


def _product_unit(first: str, second: str) -> str:
    if first and second:
        return f"{first}·{second}"
    return ""


def calculate_psd(profile: Profile, name: str = "") -> Profile:
    if profile.kind == "psd":
        raise ValueError("Cannot calculate a PSD from another PSD")
    spacing_values = np.diff(profile.coordinates)
    if not np.allclose(spacing_values, np.mean(spacing_values), rtol=1e-4, atol=0.0):
        raise ValueError("PSD calculation requires uniformly spaced coordinates")
    values = profile.values
    spacing = float(np.mean(spacing_values))
    transform = np.fft.rfft(values)
    psd = spacing * np.abs(transform) ** 2 / values.size
    psd[0] = 0.0
    if values.size % 2:
        psd[1:] *= 2.0
    else:
        psd[1:-1] *= 2.0
    frequencies = np.fft.rfftfreq(values.size, spacing)
    frequency_unit = f"1/{profile.coordinate_unit}" if profile.coordinate_unit else ""
    value_unit = f"{profile.value_unit}²·{profile.coordinate_unit}" if profile.value_unit and profile.coordinate_unit else ""
    return Profile(frequencies, psd, name or f"{profile.name}_psd", frequency_unit, value_unit, "psd", profile.kind, profile.coordinate_unit, profile.value_unit)


def _height_psd_in_mm(psd: Profile) -> Profile:
    if psd.kind != "psd":
        raise ValueError("Select a PSD profile")
    if psd.source_kind not in ("height", "profile"):
        raise ValueError("Strehl analysis requires a height PSD; convert slope to height first")
    x_factor = _conversion_factor(psd.source_coordinate_unit, _LENGTH_FACTORS, "source coordinate")
    height_factor = _conversion_factor(psd.source_value_unit, _LENGTH_FACTORS, "source height")
    frequencies_per_mm = psd.coordinates * (1e-3 / x_factor)
    psd_mm3 = psd.values * (height_factor / 1e-3) ** 2 * (x_factor / 1e-3)
    return Profile(frequencies_per_mm, psd_mm3, psd.name, "1/mm", "mm³", "psd", "height", "mm", "mm")


def psd_log_slope(psd: Profile) -> float:
    return psd_log_fit(psd)[0]


def psd_log_fit(psd: Profile) -> Tuple[float, float]:
    valid = (psd.coordinates > 0) & (psd.values > 0)
    if np.count_nonzero(valid) < 2:
        raise ValueError("PSD needs at least two positive samples")
    slope, intercept = np.polyfit(np.log(psd.coordinates[valid]), np.log(psd.values[valid]), 1)
    return float(slope), float(intercept)


def full_width_half_maximum(profile: Profile) -> float:
    level = np.max(profile.values) / 2.0
    differences = profile.values - level
    crossings = []
    for index in range(profile.values.size - 1):
        if differences[index] == 0:
            crossings.append(profile.coordinates[index])
        elif differences[index] * differences[index + 1] < 0:
            fraction = -differences[index] / (differences[index + 1] - differences[index])
            crossings.append(profile.coordinates[index] + fraction * (profile.coordinates[index + 1] - profile.coordinates[index]))
    if differences[-1] == 0:
        crossings.append(profile.coordinates[-1])
    if len(crossings) < 2:
        raise ValueError("Profile has fewer than two half-maximum crossings")
    return float(max(crossings) - min(crossings))


def strehl_ratio(psd: Profile, energy_kev: float, grazing_mrad: float, image_urad: float) -> Tuple[float, float]:
    if energy_kev <= 0 or grazing_mrad <= 0 or image_urad <= 0:
        raise ValueError("Energy, grazing angle, and image angle must be positive")
    canonical = _height_psd_in_mm(psd)
    wavelength_nm = 1.23984 / energy_kev
    grazing_rad = grazing_mrad / 1000.0
    width_mm = np.sqrt(2.0) * wavelength_nm / image_urad / np.sin(grazing_rad)
    integrand = canonical.values * (1.0 - np.exp(-(width_mm * canonical.coordinates) ** 2))
    integral = trapezoid(integrand, canonical.coordinates)
    factor = (4.0 * np.pi * np.sin(grazing_rad) / (wavelength_nm * 1e-6)) ** 2
    phase_variance = max(0.0, float(factor * integral))
    return float(np.exp(-phase_variance)), float(width_mm)


def strehl_study(
    profile: Profile,
    error_kind: str,
    error_min: float,
    error_max: float,
    error_step: float,
    energy_kev: float,
    grazing_mrad: float,
    image_urad: float,
) -> Profile:
    if error_step <= 0 or error_max < error_min:
        raise ValueError("Error step must be positive and maximum must not be below minimum")
    errors = np.arange(error_min, error_max + error_step * 0.5, error_step)
    if profile.kind not in ("height", "slope"):
        raise ValueError("Strehl study requires a tagged height or slope profile")
    if profile.kind != error_kind:
        raise ValueError(f"Selected profile is {profile.kind}; choose a matching error type")
    if error_kind == "height":
        x_mm = profile.coordinates * _conversion_factor(profile.coordinate_unit, _LENGTH_FACTORS, "coordinate") / 1e-3
        values = profile.values * _conversion_factor(profile.value_unit, _LENGTH_FACTORS, "height") / 1e-3
        baseline = float(np.sqrt(np.mean(values**2)))
    else:
        x_m = profile.coordinates * _conversion_factor(profile.coordinate_unit, _LENGTH_FACTORS, "coordinate")
        slopes = profile.values * _conversion_factor(profile.value_unit, _ANGLE_FACTORS, "slope")
        baseline = float(np.sqrt(np.mean(slopes**2)))
    if baseline == 0:
        raise ValueError("The source profile has zero RMS error")
    ratios = []
    for error in errors:
        target = error * 1e-6
        if error_kind == "height":
            scaled = Profile(x_mm, values * (target / baseline), "scaled_height", "mm", "mm", "height")
        else:
            scaled_slopes = slopes * (target / baseline)
            heights_m = cumulative_trapezoid(scaled_slopes, x_m, initial=0.0)
            heights_m -= np.mean(heights_m)
            scaled = Profile(x_m / 1e-3, heights_m / 1e-3, "scaled_height", "mm", "mm", "height")
        ratios.append(strehl_ratio(calculate_psd(scaled), energy_kev, grazing_mrad, image_urad)[0])
    unit = "nm" if error_kind == "height" else "µrad"
    return Profile(errors, np.asarray(ratios), "strehl_study", unit, "dimensionless", "strehl_study")


def synthesize_profile(
    name: str,
    error_kind: str,
    target_error: float,
    psd_slope: float,
    point_count: int,
    spacing: float,
    frequency_min: int,
    frequency_max: int,
    seed: float,
    coordinate_unit: str = "",
    value_unit: str = "",
) -> Profile:
    if point_count < 2 or spacing <= 0 or frequency_min < 1 or frequency_max < frequency_min:
        raise ValueError("Invalid synthesis grid or frequency range")
    x = (np.arange(point_count) - (point_count - 1) / 2.0) * spacing
    fundamental = point_count / (((point_count - 1) * spacing) * point_count + 1.0)
    frequencies = fundamental * np.arange(frequency_min, frequency_max + 1)
    amplitudes = 1e-10 * frequencies ** (psd_slope / 2.0)
    rng = np.random.default_rng(int(abs(seed) * (2**32 - 1)) % 2**32)
    phases = rng.uniform(-np.pi, np.pi, frequencies.size)
    values = np.sum(amplitudes[:, None] * np.cos(-2.0 * np.pi * frequencies[:, None] * x + phases[:, None]), axis=0)
    if error_kind not in ("height", "slope"):
        raise ValueError("Error kind must be height or slope")
    if not coordinate_unit.strip() or not value_unit.strip():
        raise ValueError("Coordinate and value units are required")
    profile = Profile(x, values, name or "mirror", coordinate_unit.strip(), value_unit.strip(), error_kind)
    measured = rms_profile_values(profile)
    if measured == 0:
        raise ValueError("Generated profile has zero RMS error")
    profile.values *= target_error / measured
    return profile


def profile_to_surface(profile: Profile, flat_count: int, flat_extent: float, varying_axis: str) -> Surface:
    if flat_count < 2 or flat_extent <= 0:
        raise ValueError("Flat dimension needs at least two points and positive extent")
    flat = np.linspace(-flat_extent / 2.0, flat_extent / 2.0, flat_count)
    if varying_axis == "x":
        return Surface(profile.coordinates.copy(), flat, np.repeat(profile.values[:, None], flat_count, axis=1), profile.name, profile.coordinate_unit, profile.coordinate_unit, profile.value_unit)
    if varying_axis == "y":
        return Surface(flat, profile.coordinates.copy(), np.repeat(profile.values[None, :], flat_count, axis=0), profile.name, profile.coordinate_unit, profile.coordinate_unit, profile.value_unit)
    raise ValueError("varying_axis must be 'x' or 'y'")
