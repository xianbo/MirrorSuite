import tkinter as tk
import json
import os
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from .background import BackgroundJobController, JobState, MainThreadCallbackQueue
from .simulation import EllipseFitResult, RayMappingParameters, fit_ellipse_profile, load_combined_config, load_simulation_config, save_combined_config, save_simulation_config, save_simulation_result, simulate
from .surface import (
    ANALYSIS_CONFIG_DEFAULTS,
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
    inspect_excel_columns,
    load_datasets,
    load_analysis_config,
    load_excel_profile,
    profile_to_surface,
    psd_frequency_to_wavelength,
    profile_from_pasted_table,
    psd_wavelength_to_frequency,
    psd_log_fit,
    read_surface,
    read_surface_legacy,
    rms_profile_values,
    resample_uniform_profile,
    remove_polynomial_profile,
    scale_profile_values,
    slope_to_height_profile,
    strehl_ratio,
    strehl_study,
    surface_statistics,
    surface_from_pasted_data,
    synthesize_profile,
    write_profile,
    write_surface,
)

Dataset = Union[Profile, Surface]


def simulation_autozoom_limits(coordinates, curves, sigmas, scale: float = 10.0):
    coordinates = np.asarray(coordinates, dtype=float)
    bounds = []
    for curve, sigma in zip(curves, sigmas):
        values = np.asarray(curve, dtype=float)
        valid = np.isfinite(coordinates) & np.isfinite(values) & (values > 0)
        weight = np.sum(values[valid])
        if weight <= 0 or not np.isfinite(sigma) or sigma <= 0:
            continue
        center = float(np.sum(coordinates[valid] * values[valid]) / weight)
        bounds.append((center - scale * sigma, center + scale * sigma))
    if not bounds:
        return None
    return min(bound[0] for bound in bounds), max(bound[1] for bound in bounds)


def save_analysis_config_atomic(path, values: dict) -> None:
    config = dict(ANALYSIS_CONFIG_DEFAULTS)
    config.update({key: values[key] for key in config if key in values})
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.tmp")
    temporary.write_text(json.dumps(config, indent=2), encoding="utf-8")
    temporary.replace(destination)


class MirrorSuiteApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("MirrorSuite — Waviness Control")
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        self.geometry(f"{min(1800, max(900, screen_width - 80))}x{min(1000, max(650, screen_height - 120))}")
        self.minsize(min(1000, max(700, screen_width - 160)), min(650, max(500, screen_height - 160)))
        self.datasets = {}
        self.current: Optional[str] = None
        self.status = tk.StringVar(value="Ready")
        self.current_name = tk.StringVar(value="No dataset selected")
        config_directory = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "MirrorSuite"
        self.last_config_path = config_directory / "simulation.json"
        self.last_analysis_config_path = config_directory / "analysis.json"
        self.last_simulation_result = None
        self._suspend_simulation_invalidation = False
        self.ellipse_fit_result: Optional[EllipseFitResult] = None
        self.ellipse_fit_source_name: Optional[str] = None
        self.ellipse_result_text = tk.StringVar(value="")
        self.job_status = tk.StringVar(value="")
        self._closing = False
        self._callback_queue = MainThreadCallbackQueue()
        self.jobs = BackgroundJobController(self._callback_queue.schedule, on_state_change=self._on_job_state)
        self._configure_style()
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._callback_poll_id = self.after(20, self._drain_background_callbacks)

    def _configure_style(self) -> None:
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Title.TLabel", font=("Segoe UI", 17, "bold"))
        style.configure("Section.TLabelframe.Label", font=("Segoe UI", 10, "bold"))

    def _build_ui(self) -> None:
        header = ttk.Frame(self, padding=(16, 12))
        header.pack(fill="x")
        ttk.Label(header, text="MirrorSuite", style="Title.TLabel").pack(side="left")
        ttk.Label(header, textvariable=self.status).pack(side="right")
        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        controls_host = ttk.Frame(body)
        plots = ttk.Frame(body)
        simulation_toggle = ttk.Frame(body, width=28)
        simulation_host = ttk.Frame(body)
        simulation_results = ttk.Frame(body)
        body.add(controls_host, weight=1)
        body.add(plots, weight=4)
        body.add(simulation_toggle, weight=0)
        body.add(simulation_host, weight=2)
        body.add(simulation_results, weight=4)
        simulation_toggle.pack_propagate(False)
        self.simulation_body = body
        self.simulation_host_pane = simulation_host
        self.simulation_results_pane = simulation_results
        self.simulation_visible = True
        self.simulation_toggle_button = ttk.Button(simulation_toggle, text="▶", width=2, command=self._toggle_simulation_panel)
        self.simulation_toggle_button.pack(fill="both", expand=True)
        controls = self._scrollable_panel(controls_host, padding=8)
        simulation_inputs = self._scrollable_panel(simulation_host, padding=(8, 0, 6, 0))
        self._build_controls(controls)
        plot_header = ttk.Frame(plots)
        plot_header.pack(fill="x", pady=(0, 4))
        ttk.Label(plot_header, text="Profile / Surface", style="Title.TLabel").pack(side="left")
        self.plot_x_log = tk.BooleanVar(value=False)
        self.plot_y_log = tk.BooleanVar(value=False)
        ttk.Checkbutton(plot_header, text="X log", variable=self.plot_x_log, command=self.plot_current).pack(side="right")
        ttk.Checkbutton(plot_header, text="Y log", variable=self.plot_y_log, command=self.plot_current).pack(side="right", padx=(0, 6))
        self.figure, self.axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plots)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.canvas, plots, pack_toolbar=True).update()
        ttk.Label(plots, textvariable=self.ellipse_result_text, justify="left", wraplength=760).pack(fill="x", padx=6, pady=(4, 6))
        self._build_simulation_panel(simulation_inputs, simulation_results)
        self.after(100, lambda: self._set_initial_pane_widths(body))

    def _scrollable_panel(self, parent: ttk.Frame, padding=0) -> ttk.Frame:
        canvas = tk.Canvas(parent, highlightthickness=0, borderwidth=0)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        content = ttk.Frame(canvas, padding=padding)
        window = canvas.create_window((0, 0), window=content, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        def resize_content(event) -> None:
            canvas.itemconfigure(window, width=event.width)

        def update_region(event=None) -> None:
            canvas.configure(scrollregion=canvas.bbox("all"))

        def scroll(event) -> None:
            delta = -1 if event.delta > 0 else 1
            canvas.yview_scroll(delta * 3, "units")

        canvas.bind("<Configure>", resize_content)
        content.bind("<Configure>", update_region)
        canvas.bind("<Enter>", lambda event: canvas.bind_all("<MouseWheel>", scroll))
        canvas.bind("<Leave>", lambda event: canvas.unbind_all("<MouseWheel>"))
        return content

    def _set_initial_pane_widths(self, body: ttk.Panedwindow) -> None:
        body.update_idletasks()
        total_width = body.winfo_width()
        control_width = 580
        toggle_width = 28
        simulation_input_width = 390
        plot_width = max(400, (total_width - control_width - toggle_width - simulation_input_width) // 2)
        body.sashpos(0, control_width)
        body.sashpos(1, control_width + plot_width)
        body.sashpos(2, control_width + plot_width + toggle_width)
        body.sashpos(3, control_width + plot_width + toggle_width + simulation_input_width)

    def _toggle_simulation_panel(self) -> None:
        if self.simulation_visible:
            self.simulation_body.forget(self.simulation_host_pane)
            self.simulation_body.forget(self.simulation_results_pane)
            self.simulation_toggle_button.configure(text="◀")
            self.simulation_visible = False
            self.after_idle(self._size_collapsed_simulation)
        else:
            self.simulation_body.add(self.simulation_host_pane, weight=2)
            self.simulation_body.add(self.simulation_results_pane, weight=4)
            self.simulation_toggle_button.configure(text="▶")
            self.simulation_visible = True
            self.after_idle(lambda: self._set_initial_pane_widths(self.simulation_body))

    def _size_collapsed_simulation(self) -> None:
        self.simulation_body.update_idletasks()
        total_width = self.simulation_body.winfo_width()
        self.simulation_body.sashpos(0, 580)
        self.simulation_body.sashpos(1, max(980, total_width - 28))

    def _section(self, parent: ttk.Frame, title: str) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text=title, padding=8, style="Section.TLabelframe")
        frame.pack(fill="x", pady=(0, 8))
        return frame

    def _build_controls(self, parent: ttk.Frame) -> None:
        configuration = ttk.LabelFrame(parent, text="Configuration", padding=6)
        configuration.pack(side="bottom", fill="x", pady=(8, 0))
        ttk.Button(configuration, text="Save configuration…", command=self.save_combined_configuration).pack(side="left", fill="x", expand=True)
        ttk.Button(configuration, text="Load configuration…", command=self.load_combined_configuration).pack(side="left", fill="x", expand=True, padx=(5, 0))
        columns = ttk.Frame(parent)
        columns.pack(side="top", fill="both", expand=True)
        primary = ttk.Frame(columns)
        primary.pack(side="left", fill="both", expand=True, padx=(0, 4))
        analysis_column = ttk.Frame(columns)
        analysis_column.pack(side="left", fill="both", expand=True, padx=(4, 0))

        data = self._section(primary, "Data")
        ttk.Button(data, text="Load 1D / 2D data…", command=self.open_dataset).pack(fill="x")
        ttk.Button(data, text="Open Igor 2D surface…", command=self.open_surface).pack(fill="x", pady=(5, 0))
        ttk.Button(data, text="Open legacy surface…", command=self.open_legacy_surface).pack(fill="x", pady=(5, 0))
        paste_row = ttk.Frame(data)
        paste_row.pack(fill="x", pady=(5, 0))
        ttk.Button(paste_row, text="Paste 1D…", command=self.paste_1d_dialog).pack(side="left", fill="x", expand=True)
        ttk.Button(paste_row, text="Paste 2D…", command=self.paste_2d_dialog).pack(side="left", fill="x", expand=True, padx=(5, 0))
        self.selector = ttk.Combobox(data, state="readonly", width=34)
        self.selector.pack(fill="x", pady=(8, 0))
        self.selector.bind("<<ComboboxSelected>>", self.select_dataset)
        ttk.Label(data, textvariable=self.current_name, wraplength=260, justify="left").pack(fill="x", pady=(5, 0))
        ttk.Button(data, text="Save selected…", command=self.save_selected).pack(fill="x", pady=(5, 0))

        metadata_section = self._section(primary, "Profile metadata")
        metadata = ttk.Frame(metadata_section)
        metadata.pack(fill="x", pady=(0, 6))
        self.profile_type = tk.StringVar(value="profile")
        self.profile_coordinate_unit = tk.StringVar(value="")
        self.profile_value_unit = tk.StringVar(value="")
        ttk.Label(metadata, text="Profile type").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Combobox(metadata, textvariable=self.profile_type, values=("height", "slope", "profile", "psd"), state="readonly", width=11).grid(row=0, column=1, sticky="ew", pady=2)
        ttk.Label(metadata, text="Coordinate unit").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Entry(metadata, textvariable=self.profile_coordinate_unit, width=12).grid(row=1, column=1, sticky="ew", pady=2)
        ttk.Label(metadata, text="Value unit").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Entry(metadata, textvariable=self.profile_value_unit, width=12).grid(row=2, column=1, sticky="ew", pady=2)
        metadata.columnconfigure(1, weight=1)
        ttk.Button(metadata_section, text="Apply profile metadata", command=self.apply_profile_metadata).pack(fill="x", pady=(0, 7))
        conversion = ttk.Frame(metadata_section)
        conversion.pack(fill="x")
        ttk.Button(conversion, text="Height → slope", command=self.height_to_slope).pack(side="left", fill="x", expand=True)
        ttk.Button(conversion, text="Slope → height", command=self.slope_to_height).pack(side="left", fill="x", expand=True, padx=(5, 0))

        view = self._section(primary, "Extract & integrate")
        self.x_location = self._entry(view, "X location", "0")
        self.y_location = self._entry(view, "Y location", "0")
        row = ttk.Frame(view)
        row.pack(fill="x", pady=(5, 0))
        ttk.Button(row, text="Extract lines", command=self.extract).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Plot", command=self.plot_current).pack(side="left", fill="x", expand=True, padx=(5, 0))
        ttk.Button(view, text="Integrate over X", command=lambda: self.integrate("x")).pack(fill="x", pady=(5, 0))
        ttk.Button(view, text="Integrate over Y", command=lambda: self.integrate("y")).pack(fill="x", pady=(5, 0))

        analysis = self._section(analysis_column, "Analysis")
        coordinates = ttk.LabelFrame(analysis, text="Coordinate grid", padding=6)
        coordinates.pack(fill="x", pady=(0, 7))
        ttk.Button(coordinates, text="Resample to uniform spacing", command=self.resample_uniform).grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 5))
        self.profile_pixel_size = tk.StringVar(value="")
        ttk.Label(coordinates, text="Pixel size").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Entry(coordinates, textvariable=self.profile_pixel_size, width=12).grid(row=1, column=1, sticky="ew", padx=4, pady=2)
        ttk.Button(coordinates, text="Assign", command=lambda: self._run(self.assign_selected_pixel_size)).grid(row=1, column=2, sticky="ew", pady=2)
        self.profile_value_scale = tk.StringVar(value="1")
        ttk.Label(coordinates, text="Y value scale").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Entry(coordinates, textvariable=self.profile_value_scale, width=12).grid(row=2, column=1, sticky="ew", padx=4, pady=2)
        ttk.Button(coordinates, text="Scale values", command=lambda: self._run(self.scale_selected_profile_values)).grid(row=2, column=2, sticky="ew", pady=2)
        ttk.Button(coordinates, text="Centralize coordinates", command=lambda: self._run(self.centralize_selected_profile)).grid(row=3, column=0, columnspan=3, sticky="ew", pady=(3, 0))
        psd_conversion = ttk.Frame(coordinates)
        psd_conversion.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(5, 0))
        ttk.Button(psd_conversion, text="Wavelength → frequency", command=lambda: self._run(self.convert_selected_psd_to_frequency)).pack(side="left", fill="x", expand=True)
        ttk.Button(psd_conversion, text="Frequency → wavelength", command=lambda: self._run(self.convert_selected_psd_to_wavelength)).pack(side="left", fill="x", expand=True, padx=(5, 0))
        coordinates.columnconfigure(1, weight=1)
        crop = ttk.LabelFrame(analysis, text="Crop profile", padding=6)
        crop.pack(fill="x", pady=(0, 7))
        self.crop_range_min = tk.StringVar(value="")
        self.crop_range_max = tk.StringVar(value="")
        ttk.Label(crop, text="Range start").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Entry(crop, textvariable=self.crop_range_min, width=12).grid(row=0, column=1, sticky="ew", padx=4, pady=2)
        ttk.Label(crop, text="Range end").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Entry(crop, textvariable=self.crop_range_max, width=12).grid(row=1, column=1, sticky="ew", padx=4, pady=2)
        self.crop_range_unit = tk.StringVar(value="Range uses profile coordinate unit")
        ttk.Label(crop, textvariable=self.crop_range_unit, wraplength=245).grid(row=2, column=0, columnspan=2, sticky="w", pady=(2, 4))
        ttk.Button(crop, text="Crop profile", command=lambda: self._run(self.crop_selected_profile)).grid(row=3, column=0, columnspan=2, sticky="ew")
        crop.columnconfigure(1, weight=1)
        ellipse = ttk.LabelFrame(analysis, text="Ellipse fit", padding=6)
        ellipse.pack(fill="x", pady=(0, 7))
        self.fit_p = tk.StringVar(value="30")
        self.fit_q = tk.StringVar(value="0.5")
        self.fit_theta = tk.StringVar(value="3")
        self.fit_fix_p = tk.BooleanVar(value=False)
        self.fit_fix_q = tk.BooleanVar(value=False)
        self.fit_fix_theta = tk.BooleanVar(value=False)
        self.fit_range_min = tk.StringVar(value="")
        self.fit_range_max = tk.StringVar(value="")
        self.fit_xc_limit = tk.StringVar(value="2")
        for row_index, (label, variable, fixed) in enumerate((
            ("p (m)", self.fit_p, self.fit_fix_p),
            ("q (m)", self.fit_q, self.fit_fix_q),
            ("θ (mrad)", self.fit_theta, self.fit_fix_theta),
        )):
            ttk.Label(ellipse, text=label).grid(row=row_index, column=0, sticky="w", pady=2)
            ttk.Entry(ellipse, textvariable=variable, width=10).grid(row=row_index, column=1, sticky="ew", padx=4, pady=2)
            ttk.Checkbutton(ellipse, text="Fix", variable=fixed).grid(row=row_index, column=2, sticky="w", pady=2)
        ttk.Label(ellipse, text="Range start").grid(row=3, column=0, sticky="w", pady=2)
        ttk.Entry(ellipse, textvariable=self.fit_range_min, width=10).grid(row=3, column=1, columnspan=2, sticky="ew", padx=4, pady=2)
        ttk.Label(ellipse, text="Range end").grid(row=4, column=0, sticky="w", pady=2)
        ttk.Entry(ellipse, textvariable=self.fit_range_max, width=10).grid(row=4, column=1, columnspan=2, sticky="ew", padx=4, pady=2)
        ttk.Label(ellipse, text="xc limit (±mm)").grid(row=5, column=0, sticky="w", pady=2)
        ttk.Entry(ellipse, textvariable=self.fit_xc_limit, width=10).grid(row=5, column=1, columnspan=2, sticky="ew", padx=4, pady=2)
        self.fit_range_unit = tk.StringVar(value="Range uses profile coordinate unit")
        ttk.Label(ellipse, textvariable=self.fit_range_unit, wraplength=245).grid(row=6, column=0, columnspan=3, sticky="w", pady=(2, 4))
        ttk.Button(ellipse, text="Fit ellipse", command=lambda: self._run(self.fit_ellipse)).grid(row=7, column=0, columnspan=3, sticky="ew")
        ellipse.columnconfigure(1, weight=1)

        polynomial = ttk.LabelFrame(analysis, text="Polynomial removal", padding=6)
        polynomial.pack(fill="x", pady=(0, 7))
        self.fit_polynomial_orders = tk.StringVar(value="1,2,3")
        ttk.Label(polynomial, text="Orders").pack(side="left")
        ttk.Entry(polynomial, textvariable=self.fit_polynomial_orders, width=10).pack(side="left", fill="x", expand=True, padx=5)
        ttk.Button(polynomial, text="Remove", command=lambda: self._run(self.remove_profile_polynomials)).pack(side="right")
        ttk.Button(analysis, text="RMS height & slope", command=self.analyze).pack(fill="x")
        ttk.Button(analysis, text="Calculate PSD", command=self.make_psd).pack(fill="x", pady=(5, 0))
        ttk.Button(analysis, text="Fit log(PSD) slope", command=self.fit_psd).pack(fill="x", pady=(5, 0))
        ttk.Button(analysis, text="Strehl ratio…", command=self.strehl_dialog).pack(fill="x", pady=(5, 0))
        ttk.Button(analysis, text="Strehl error study…", command=self.study_dialog).pack(fill="x", pady=(5, 0))
        smoothing = ttk.Frame(analysis)
        smoothing.pack(fill="x", pady=(8, 0))
        ttk.Label(smoothing, text="Gaussian σ (coordinate unit)").pack(side="left")
        self.gaussian_sigma = ttk.Entry(smoothing, width=9)
        self.gaussian_sigma.insert(0, "1")
        self.gaussian_sigma.pack(side="right")
        ttk.Button(analysis, text="Create Gaussian-smoothed profile", command=self.smooth_profile).pack(fill="x", pady=(5, 0))
        self._restore_analysis_configuration()

        creation = self._section(primary, "Synthetic surfaces")
        ttk.Button(creation, text="Create 1D profile…", command=lambda: self.synthesis_dialog(None)).pack(fill="x")
        ttk.Button(creation, text="Create 2D varying in X…", command=lambda: self.synthesis_dialog("x")).pack(fill="x", pady=(5, 0))
        ttk.Button(creation, text="Create 2D varying in Y…", command=lambda: self.synthesis_dialog("y")).pack(fill="x", pady=(5, 0))
        okona = self._section(primary, "OKONA export")
        ttk.Button(okona, text="Export selected height profile…", command=lambda: self._run(self.export_selected_okona_height)).pack(fill="x")
        ttk.Button(okona, text="Export selected PSD…", command=lambda: self._run(self.export_selected_okona_psd)).pack(fill="x", pady=(5, 0))

    def _entry(self, parent: ttk.Frame, label: str, default: str) -> ttk.Entry:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label).pack(side="left")
        entry = ttk.Entry(row, width=12)
        entry.insert(0, default)
        entry.pack(side="right")
        return entry

    def _analysis_config_values(self) -> dict:
        return {
            "profile_type": self.profile_type.get(),
            "profile_coordinate_unit": self.profile_coordinate_unit.get(),
            "profile_value_unit": self.profile_value_unit.get(),
            "fit_p": self.fit_p.get(),
            "fit_q": self.fit_q.get(),
            "fit_theta": self.fit_theta.get(),
            "fit_fix_p": self.fit_fix_p.get(),
            "fit_fix_q": self.fit_fix_q.get(),
            "fit_fix_theta": self.fit_fix_theta.get(),
            "fit_range_min": self.fit_range_min.get(),
            "fit_range_max": self.fit_range_max.get(),
            "fit_xc_limit_mm": self.fit_xc_limit.get(),
            "profile_pixel_size": self.profile_pixel_size.get(),
            "profile_value_scale": self.profile_value_scale.get(),
            "polynomial_orders": self.fit_polynomial_orders.get(),
            "gaussian_sigma": self.gaussian_sigma.get(),
        }

    def _restore_analysis_configuration(self) -> None:
        try:
            config = load_analysis_config(self.last_analysis_config_path)
            self.profile_type.set(str(config["profile_type"]))
            self.profile_coordinate_unit.set(str(config["profile_coordinate_unit"]))
            self.profile_value_unit.set(str(config["profile_value_unit"]))
            self.fit_p.set(str(config["fit_p"]))
            self.fit_q.set(str(config["fit_q"]))
            self.fit_theta.set(str(config["fit_theta"]))
            self.fit_fix_p.set(bool(config["fit_fix_p"]))
            self.fit_fix_q.set(bool(config["fit_fix_q"]))
            self.fit_fix_theta.set(bool(config["fit_fix_theta"]))
            self.fit_range_min.set(str(config["fit_range_min"]))
            self.fit_range_max.set(str(config["fit_range_max"]))
            self.fit_xc_limit.set(str(config["fit_xc_limit_mm"]))
            self.profile_pixel_size.set(str(config["profile_pixel_size"]))
            self.profile_value_scale.set(str(config["profile_value_scale"]))
            self.fit_polynomial_orders.set(str(config["polynomial_orders"]))
            self.gaussian_sigma.delete(0, "end")
            self.gaussian_sigma.insert(0, str(config["gaussian_sigma"]))
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    def _save_analysis_configuration(self) -> None:
        save_analysis_config_atomic(self.last_analysis_config_path, self._analysis_config_values())

    def _apply_analysis_config(self, config: dict) -> None:
        values = dict(ANALYSIS_CONFIG_DEFAULTS)
        values.update({key: config[key] for key in values if key in config})
        self.profile_type.set(str(values["profile_type"]))
        self.profile_coordinate_unit.set(str(values["profile_coordinate_unit"]))
        self.profile_value_unit.set(str(values["profile_value_unit"]))
        self.fit_p.set(str(values["fit_p"]))
        self.fit_q.set(str(values["fit_q"]))
        self.fit_theta.set(str(values["fit_theta"]))
        self.fit_fix_p.set(bool(values["fit_fix_p"]))
        self.fit_fix_q.set(bool(values["fit_fix_q"]))
        self.fit_fix_theta.set(bool(values["fit_fix_theta"]))
        self.fit_range_min.set(str(values["fit_range_min"]))
        self.fit_range_max.set(str(values["fit_range_max"]))
        self.fit_xc_limit.set(str(values["fit_xc_limit_mm"]))
        self.profile_pixel_size.set(str(values["profile_pixel_size"]))
        self.profile_value_scale.set(str(values["profile_value_scale"]))
        self.fit_polynomial_orders.set(str(values["polynomial_orders"]))
        self.gaussian_sigma.delete(0, "end")
        self.gaussian_sigma.insert(0, str(values["gaussian_sigma"]))

    def save_combined_configuration(self) -> None:
        path = filedialog.asksaveasfilename(title="Save MirrorSuite configuration", defaultextension=".json", filetypes=[("JSON configuration", "*.json")], initialfile="mirrorsuite_config.json")
        if path:
            def action() -> None:
                save_combined_config(path, self._simulation_config_values(), self._analysis_config_values())
                self.status.set(f"Saved configuration to {Path(path).name}")
            self._run(action)

    def load_combined_configuration(self) -> None:
        path = filedialog.askopenfilename(title="Load MirrorSuite configuration", filetypes=[("JSON configuration", "*.json"), ("All files", "*.*")])
        if not path:
            return
        def action() -> None:
            simulation, analysis = load_combined_config(path)
            self._apply_simulation_config(simulation)
            self._apply_analysis_config(analysis)
            save_simulation_config(self.last_config_path, self._simulation_config_values())
            self._save_analysis_configuration()
            self.status.set(f"Loaded configuration {Path(path).name}")
        self._run(action)

    def _on_close(self) -> None:
        self._closing = True
        try:
            try:
                self._save_analysis_configuration()
                save_simulation_config(self.last_config_path, self._simulation_config_values())
            except OSError:
                pass
        finally:
            self.jobs.shutdown(wait=False)
            self._callback_queue.clear()
            if hasattr(self, "_callback_poll_id"):
                try:
                    self.after_cancel(self._callback_poll_id)
                except tk.TclError:
                    pass
            self.destroy()

    def _drain_background_callbacks(self) -> None:
        if self._closing:
            return
        try:
            self._callback_queue.drain()
        finally:
            if not self._closing:
                self._callback_poll_id = self.after(20, self._drain_background_callbacks)

    def _on_job_state(self, state: JobState) -> None:
        if hasattr(self, "cancel_job_button"):
            self.cancel_job_button.configure(state="normal" if state.busy else "disabled")
        if state.busy:
            text = "Working…" if state.progress is None else f"Working… {state.progress:.0%}"
            self.job_status.set(text)
        else:
            self.job_status.set("")

    def _background_error(self, error: BaseException) -> None:
        messagebox.showerror("MirrorSuite", str(error), parent=self)
        self.status.set("Operation failed")

    def _cancel_background_job(self) -> None:
        if self.jobs.cancel():
            self.status.set("Cancelling operation…")

    def _build_simulation_panel(self, inputs: ttk.Frame, results: ttk.Frame) -> None:
        ttk.Label(inputs, text="Focal Beam Simulation", style="Title.TLabel").pack(anchor="w", pady=(6, 10))

        method = self._section(inputs, "Method")
        self.sim_method = tk.StringVar(value="Ray mapping")
        ttk.Radiobutton(method, text="Geometric ray-density mapping", variable=self.sim_method, value="Ray mapping").pack(anchor="w")
        ttk.Radiobutton(method, text="Elliptical ray tracing", variable=self.sim_method, value="Ray tracing").pack(anchor="w")
        ttk.Radiobutton(method, text="Hybrid ray + wave optics", variable=self.sim_method, value="Hybrid").pack(anchor="w")
        ttk.Radiobutton(method, text="Stationary phase integration", variable=self.sim_method, value="Stationary phase").pack(anchor="w")
        ttk.Radiobutton(method, text="Direct Fresnel–Kirchhoff", variable=self.sim_method, value="Fresnel–Kirchhoff").pack(anchor="w")
        self.sim_method.trace_add("write", lambda *_: self._update_simulation_states())

        source = self._section(inputs, "Source")
        self.sim_source_kind = tk.StringVar(value="point")
        self.sim_source_sigma = tk.StringVar(value="5")
        self.sim_divergence_kind = tk.StringVar(value="uniform")
        self.sim_divergence_width = tk.StringVar(value="0")
        self._simulation_choice(source, "Source size", self.sim_source_kind, ("point", "gaussian"))
        self.sim_source_entry = self._simulation_value(source, "Source σ (µm)", self.sim_source_sigma)
        self._simulation_choice(source, "Divergence", self.sim_divergence_kind, ("uniform", "gaussian"))
        self.sim_divergence_entry = self._simulation_value(source, "Half-width / σ (µrad)", self.sim_divergence_width)
        self.sim_source_kind.trace_add("write", lambda *_: self._update_simulation_states())

        geometry = self._section(inputs, "Geometry & surface")
        self.sim_p = tk.StringVar(value="30")
        self.sim_q = tk.StringVar(value="0.5")
        self.sim_theta = tk.StringVar(value="3")
        self.sim_delta_p = tk.StringVar(value="0")
        self.sim_delta_q = tk.StringVar(value="0")
        self.sim_delta_theta = tk.StringVar(value="0")
        self.sim_mirror_length = tk.StringVar(value="0")
        self.sim_input_kind = tk.StringVar(value="height")
        self.sim_coordinate_unit = tk.StringVar(value="")
        self.sim_value_unit = tk.StringVar(value="")
        self.sim_rays = tk.StringVar(value="200000")
        self.sim_energy = tk.StringVar(value="10")
        self.sim_pupil_samples = tk.StringVar(value="4096")
        self.sim_hybrid_fft_samples = tk.StringVar(value="1e5")
        self.sim_detector_offset = tk.StringVar(value="0")
        self.sim_detector_range = tk.StringVar(value="0")
        self._simulation_value(geometry, "p: source → mirror (m or inf)", self.sim_p)
        self._simulation_value(geometry, "q: mirror → focus (m)", self.sim_q)
        self._simulation_value(geometry, "Grazing angle θ (mrad)", self.sim_theta)
        self._simulation_value(geometry, "Mirror length (mm; 0 = profile)", self.sim_mirror_length)
        self._simulation_choice(geometry, "Loaded values", self.sim_input_kind, ("height", "slope"))
        self._simulation_value(geometry, "Profile coordinate unit", self.sim_coordinate_unit)
        self._simulation_value(geometry, "Profile value unit", self.sim_value_unit)
        self.sim_rays_entry = self._simulation_value(geometry, "Number of rays", self.sim_rays)
        self.sim_energy_entry = self._simulation_value(geometry, "Photon energy (keV; wave methods)", self.sim_energy)
        self.sim_pupil_entry = self._simulation_value(geometry, "Wave/pupil samples (Stationary/F-K)", self.sim_pupil_samples)
        self.sim_hybrid_fft_entry = self._simulation_value(geometry, "Hybrid FFT samples", self.sim_hybrid_fft_samples)
        self.sim_detector_offset_entry = self._simulation_value(geometry, "Detector axial offset (µm)", self.sim_detector_offset)
        self.sim_detector_range_entry = self._simulation_value(geometry, "Detector half-range (µm; 0=auto)", self.sim_detector_range)
        ttk.Button(inputs, text="Run focal simulation", command=lambda: self._run(lambda: self.run_simulation("focus"))).pack(fill="x", pady=(2, 6))
        misalignment = self._section(inputs, "Misalignment / physical placement")
        self._simulation_value(misalignment, "Δp (m)", self.sim_delta_p)
        self._simulation_value(misalignment, "Δq (m)", self.sim_delta_q)
        self._simulation_value(misalignment, "Δθ (mrad)", self.sim_delta_theta)
        ttk.Button(misalignment, text="Run misalignment simulation", command=lambda: self._run(lambda: self.run_simulation("misalignment"))).pack(fill="x", pady=(5, 0))
        ttk.Button(misalignment, text="Run full simulation", command=lambda: self._run(lambda: self.run_simulation("full"))).pack(fill="x", pady=(5, 0))
        job_controls = ttk.Frame(inputs)
        job_controls.pack(fill="x", pady=(5, 6))
        self.cancel_job_button = ttk.Button(job_controls, text="Cancel operation", command=self._cancel_background_job, state="disabled")
        self.cancel_job_button.pack(side="left")
        ttk.Label(job_controls, textvariable=self.job_status).pack(side="left", padx=(8, 0))
        self.sim_summary = tk.StringVar(value="Select a 1D profile, configure inputs, and run.")
        ttk.Label(inputs, textvariable=self.sim_summary, wraplength=400, justify="left").pack(fill="x")
        self._update_simulation_states()

        result_header = ttk.Frame(results)
        result_header.pack(fill="x", pady=(0, 6))
        ttk.Label(result_header, text="Simulation Results", style="Title.TLabel").pack(side="left")
        self.save_simulation_button = ttk.Button(result_header, text="Save calculated profiles…", command=self.save_calculated_profiles, state="disabled")
        self.save_simulation_button.pack(side="right")
        self.simulation_x_log = tk.BooleanVar(value=False)
        self.simulation_y_log = tk.BooleanVar(value=False)
        ttk.Checkbutton(result_header, text="X log", variable=self.simulation_x_log, command=self._apply_simulation_axis_scales).pack(side="right", padx=(0, 6))
        ttk.Checkbutton(result_header, text="Y log", variable=self.simulation_y_log, command=self._apply_simulation_axis_scales).pack(side="right", padx=(0, 6))
        self.simulation_figure, self.simulation_axis = plt.subplots(figsize=(5, 5), constrained_layout=True)
        self.simulation_canvas = FigureCanvasTkAgg(self.simulation_figure, master=results)
        self.simulation_canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.simulation_canvas, results, pack_toolbar=True).update()
        self._restore_last_simulation_configuration()
        for variable in self._simulation_variables().values():
            variable.trace_add("write", self._simulation_input_changed)

    @staticmethod
    def _set_axis_scales(axis, x_log: bool, y_log: bool) -> None:
        axis.set_xscale("log" if x_log else "linear")
        axis.set_yscale("log" if y_log else "linear")

    @staticmethod
    def _axis_scale_mask(x_values, y_values, x_log: bool, y_log: bool):
        mask = np.ones(np.asarray(x_values).shape, dtype=bool)
        if x_log:
            mask &= np.asarray(x_values) > 0
        if y_log:
            mask &= np.asarray(y_values) > 0
        return mask

    def _set_main_plot_defaults(self, dataset: Dataset) -> None:
        is_psd = isinstance(dataset, Profile) and dataset.kind == "psd"
        self.plot_x_log.set(is_psd)
        self.plot_y_log.set(is_psd)

    def _apply_main_axis_scales(self) -> None:
        self._set_axis_scales(self.axis, self.plot_x_log.get(), self.plot_y_log.get())
        self.canvas.draw_idle()

    def _apply_simulation_axis_scales(self) -> None:
        self._set_axis_scales(self.simulation_axis, self.simulation_x_log.get(), self.simulation_y_log.get())
        self.simulation_canvas.draw_idle()

    def _simulation_choice(self, parent: ttk.Frame, label: str, variable: tk.StringVar, choices) -> ttk.Combobox:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label).pack(side="left")
        box = ttk.Combobox(row, textvariable=variable, values=choices, state="readonly", width=12)
        box.pack(side="right")
        return box

    def _simulation_value(self, parent: ttk.Frame, label: str, variable: tk.StringVar) -> ttk.Entry:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label).pack(side="left")
        entry = ttk.Entry(row, textvariable=variable, width=13)
        entry.pack(side="right")
        return entry

    def _update_simulation_states(self) -> None:
        if hasattr(self, "sim_source_entry"):
            self.sim_source_entry.configure(state="normal" if self.sim_source_kind.get() == "gaussian" else "disabled")
        if not hasattr(self, "sim_rays_entry"):
            return
        method = self.sim_method.get()
        ray_method = method in ("Ray mapping", "Ray tracing", "Hybrid")
        wave_method = method in ("Hybrid", "Stationary phase", "Fresnel–Kirchhoff")
        fresnel_kirchhoff = method == "Fresnel–Kirchhoff"
        self.sim_rays_entry.configure(state="normal" if ray_method else "disabled")
        self.sim_energy_entry.configure(state="normal" if wave_method else "disabled")
        self.sim_pupil_entry.configure(state="normal" if method in ("Stationary phase", "Fresnel–Kirchhoff") else "disabled")
        self.sim_hybrid_fft_entry.configure(state="normal" if method == "Hybrid" else "disabled")
        self.sim_detector_offset_entry.configure(state="normal" if fresnel_kirchhoff else "disabled")
        self.sim_detector_range_entry.configure(state="normal")

    def _simulation_config_values(self) -> dict:
        return {
            "method": self.sim_method.get(),
            "input_kind": self.sim_input_kind.get(),
            "source_size_kind": self.sim_source_kind.get(),
            "source_sigma_um": self.sim_source_sigma.get(),
            "divergence_kind": self.sim_divergence_kind.get(),
            "divergence_width_urad": self.sim_divergence_width.get(),
            "p_m": self.sim_p.get(),
            "q_m": self.sim_q.get(),
            "theta_mrad": self.sim_theta.get(),
            "delta_p_m": self.sim_delta_p.get(),
            "delta_q_m": self.sim_delta_q.get(),
            "delta_theta_mrad": self.sim_delta_theta.get(),
            "mirror_length_mm": self.sim_mirror_length.get(),
            "coordinate_unit": self.sim_coordinate_unit.get(),
            "value_unit": self.sim_value_unit.get(),
            "ray_count": self.sim_rays.get(),
            "photon_energy_kev": self.sim_energy.get(),
            "pupil_samples": self.sim_pupil_samples.get(),
            "hybrid_fft_samples": self.sim_hybrid_fft_samples.get(),
            "detector_offset_um": self.sim_detector_offset.get(),
            "detector_half_range_um": self.sim_detector_range.get(),
        }

    def _simulation_variables(self) -> dict:
        return {
            "method": self.sim_method,
            "input_kind": self.sim_input_kind,
            "source_size_kind": self.sim_source_kind,
            "source_sigma_um": self.sim_source_sigma,
            "divergence_kind": self.sim_divergence_kind,
            "divergence_width_urad": self.sim_divergence_width,
            "p_m": self.sim_p,
            "q_m": self.sim_q,
            "theta_mrad": self.sim_theta,
            "delta_p_m": self.sim_delta_p,
            "delta_q_m": self.sim_delta_q,
            "delta_theta_mrad": self.sim_delta_theta,
            "mirror_length_mm": self.sim_mirror_length,
            "coordinate_unit": self.sim_coordinate_unit,
            "value_unit": self.sim_value_unit,
            "ray_count": self.sim_rays,
            "photon_energy_kev": self.sim_energy,
            "pupil_samples": self.sim_pupil_samples,
            "hybrid_fft_samples": self.sim_hybrid_fft_samples,
            "detector_offset_um": self.sim_detector_offset,
            "detector_half_range_um": self.sim_detector_range,
        }

    def _simulation_input_changed(self, *_args) -> None:
        if not self._suspend_simulation_invalidation:
            self._invalidate_simulation_result()

    def _invalidate_simulation_result(self) -> None:
        self.last_simulation_result = None
        if hasattr(self, "save_simulation_button"):
            self.save_simulation_button.configure(state="disabled")
        if hasattr(self, "simulation_axis"):
            self.simulation_axis.clear()
            self.simulation_canvas.draw_idle()
        if hasattr(self, "sim_summary"):
            self.sim_summary.set("Inputs changed; run the simulation to calculate current results.")

    def _apply_simulation_config(self, config: dict) -> None:
        self._suspend_simulation_invalidation = True
        try:
            for key, variable in self._simulation_variables().items():
                variable.set(config[key])
        finally:
            self._suspend_simulation_invalidation = False
        self._invalidate_simulation_result()
        self._update_simulation_states()

    def _restore_last_simulation_configuration(self) -> None:
        try:
            if self.last_config_path.exists():
                self._apply_simulation_config(load_simulation_config(self.last_config_path))
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    def save_simulation_configuration(self) -> None:
        path = filedialog.asksaveasfilename(title="Save simulation configuration", defaultextension=".json", filetypes=[("JSON configuration", "*.json")], initialfile="simulation_config.json")
        if path:
            self._run(lambda: save_simulation_config(path, self._simulation_config_values()))

    def load_simulation_configuration(self) -> None:
        path = filedialog.askopenfilename(title="Load simulation configuration", filetypes=[("JSON configuration", "*.json"), ("All files", "*.*")])
        if path:
            self._run(lambda: self._apply_simulation_config(load_simulation_config(path)))

    def run_simulation(self, comparison_mode: str = "focus") -> None:
        if comparison_mode == "misalignment":
            mirror_length = float(self.sim_mirror_length.get())
            selected = self.datasets.get(self.current) if self.current else None
            if isinstance(selected, Profile) and selected.kind != "psd":
                coordinate_unit = selected.coordinate_unit or self.sim_coordinate_unit.get().strip()
                if not coordinate_unit:
                    raise ValueError("Enter the loaded profile coordinate unit before running misalignment")
                simulation_profile = Profile(
                    selected.coordinates.copy(),
                    np.zeros(selected.coordinates.size),
                    f"{selected.name}_ideal",
                    coordinate_unit,
                    "nm",
                    "height",
                )
                item_name = f"ideal mirror using {selected.name} range"
            else:
                if mirror_length <= 0:
                    raise ValueError("Load a 1D profile or enter a positive mirror length for misalignment simulation")
                simulation_profile = Profile(
                    np.linspace(-mirror_length / 2.0, mirror_length / 2.0, 1001),
                    np.zeros(1001),
                    "ideal_mirror",
                    "mm",
                    "nm",
                    "height",
                )
                item_name = "ideal mirror"
        else:
            item = self._selected()
            if not isinstance(item, Profile) or item.kind not in ("height", "slope", "profile"):
                raise ValueError("Select a 1D height-error or slope-error profile")
            if item.kind in ("height", "slope") and self.sim_input_kind.get() != item.kind:
                raise ValueError(f"The selected profile is tagged as {item.kind}; set Loaded values to {item.kind}")
            coordinate_unit = self.sim_coordinate_unit.get().strip() or item.coordinate_unit
            value_unit = self.sim_value_unit.get().strip() or item.value_unit
            if not coordinate_unit:
                raise ValueError("Enter the profile coordinate unit in the simulation panel, for example mm")
            if not value_unit:
                example = "nm" if self.sim_input_kind.get() == "height" else "µrad"
                raise ValueError(f"Enter the profile value unit in the simulation panel, for example {example}")
            simulation_profile = Profile(item.coordinates.copy(), item.values.copy(), item.name, coordinate_unit, value_unit, item.kind)
            item_name = item.name
        parameters = RayMappingParameters(
            p_m=float(self.sim_p.get()),
            q_m=float(self.sim_q.get()),
            theta_mrad=float(self.sim_theta.get()),
            delta_p_m=float(self.sim_delta_p.get()),
            delta_q_m=float(self.sim_delta_q.get()),
            delta_theta_mrad=float(self.sim_delta_theta.get()),
            mirror_length_mm=float(self.sim_mirror_length.get()),
            input_kind="height" if comparison_mode == "misalignment" else self.sim_input_kind.get(),
            source_size_kind=self.sim_source_kind.get(),
            source_sigma_um=float(self.sim_source_sigma.get()),
            divergence_kind=self.sim_divergence_kind.get(),
            divergence_width_urad=float(self.sim_divergence_width.get()),
            ray_count=int(float(self.sim_rays.get())),
            photon_energy_kev=float(self.sim_energy.get()),
            pupil_samples=int(float(self.sim_pupil_samples.get())),
            hybrid_fft_samples=int(float(self.sim_hybrid_fft_samples.get())),
            detector_offset_um=float(self.sim_detector_offset.get()),
            detector_half_range_um=float(self.sim_detector_range.get()),
        )
        try:
            save_simulation_config(self.last_config_path, self._simulation_config_values())
        except OSError:
            self.status.set("Autosave unavailable; simulation will continue")
        method = self.sim_method.get()
        self.status.set(f"Running {method} simulation…")
        self.jobs.submit(
            lambda token, report: self._calculate_simulation_job(token, report, simulation_profile, method, parameters, comparison_mode),
            on_success=lambda result: self._display_simulation_result(result, parameters, comparison_mode, item_name),
            on_error=self._background_error,
            on_cancelled=lambda: self.status.set("Simulation cancelled"),
        )

    @staticmethod
    def _calculate_simulation_job(token, report, profile, method, parameters, comparison_mode):
        report(0.05)
        token.raise_if_cancelled()
        result = simulate(profile, method, parameters, comparison_mode)
        token.raise_if_cancelled()
        report(1.0)
        return result

    def _display_simulation_result(self, result, parameters, comparison_mode: str, item_name: str) -> None:
        self.last_simulation_result = result
        self.save_simulation_button.configure(state="normal")
        self.simulation_axis.clear()
        self.simulation_axis.plot(result.coordinates_um, result.ideal, linewidth=1.8, label="Ideal focus")
        if comparison_mode in ("focus", "full"):
            self.simulation_axis.plot(result.coordinates_um, result.with_error, linewidth=1.5, label=f"With {parameters.input_kind} error")
        if comparison_mode in ("misalignment", "full"):
            self.simulation_axis.plot(result.coordinates_um, result.with_misalignment, linewidth=1.5, label="With misalignment")
        if comparison_mode == "full":
            self.simulation_axis.plot(result.coordinates_um, result.with_misalignment_and_error, linewidth=1.5, label=f"With misalignment + {parameters.input_kind} error")
        if parameters.detector_half_range_um > 0:
            self.simulation_axis.set_xlim(-parameters.detector_half_range_um, parameters.detector_half_range_um)
        elif result.method == "Hybrid":
            curves = [result.ideal]
            sigmas = [result.ideal_gaussian_sigma_um]
            if comparison_mode in ("focus", "full"):
                curves.append(result.with_error)
                sigmas.append(result.error_gaussian_sigma_um)
            if comparison_mode in ("misalignment", "full"):
                curves.append(result.with_misalignment)
                sigmas.append(result.misalignment_gaussian_sigma_um)
            if comparison_mode == "full":
                curves.append(result.with_misalignment_and_error)
                sigmas.append(result.misalignment_error_gaussian_sigma_um)
            limits = simulation_autozoom_limits(result.coordinates_um, curves, sigmas)
            if limits is not None:
                self.simulation_axis.set_xlim(*limits)
        titles = {"focus": "ideal vs figure error", "misalignment": "ideal vs misalignment", "full": "four-case comparison"}
        self.simulation_axis.set(xlabel="Image-plane position (µm)", ylabel="Normalized intensity", title=f"{result.method}: {titles[comparison_mode]}")
        self.simulation_axis.grid(True, alpha=0.25)
        self.simulation_axis.legend()
        self._set_axis_scales(self.simulation_axis, self.simulation_x_log.get(), self.simulation_y_log.get())
        self.simulation_canvas.draw_idle()
        expected = f"\nExpected ideal σ = source σ × q/p: {result.expected_ideal_sigma_um:.4g} µm" if result.method == "Ray mapping" else ""
        peak_ratio = f"\nPhysical error/ideal peak ratio: {result.peak_intensity_ratio:.4g}"
        geometry = f"\nPhysical geometry: p={parameters.actual_p_m:.6g} m, q={parameters.actual_q_m:.6g} m, θ={parameters.actual_theta_rad * 1e3:.6g} mrad\nOffsets: Δp={parameters.delta_p_m:.6g} m, Δq={parameters.delta_q_m:.6g} m, Δθ={parameters.delta_theta_mrad:.6g} mrad"
        lines = [f"Ideal: RMS={result.ideal_rms_um:.4g} µm, FWHM={result.ideal_fwhm_um:.4g} µm; Gaussian σ={result.ideal_gaussian_sigma_um:.4g} µm, FWHM={result.ideal_gaussian_fwhm_um:.4g} µm{expected}"]
        if comparison_mode in ("focus", "full"):
            lines.append(f"With error: RMS={result.error_rms_um:.4g} µm, FWHM={result.error_fwhm_um:.4g} µm; Gaussian σ={result.error_gaussian_sigma_um:.4g} µm, FWHM={result.error_gaussian_fwhm_um:.4g} µm{peak_ratio}")
        if comparison_mode in ("misalignment", "full"):
            lines.append(f"With misalignment: RMS={result.misalignment_rms_um:.4g} µm, FWHM={result.misalignment_fwhm_um:.4g} µm; Gaussian σ={result.misalignment_gaussian_sigma_um:.4g} µm, FWHM={result.misalignment_gaussian_fwhm_um:.4g} µm")
        if comparison_mode == "full":
            lines.append(f"Misalignment + error: RMS={result.misalignment_error_rms_um:.4g} µm, FWHM={result.misalignment_error_fwhm_um:.4g} µm; Gaussian σ={result.misalignment_error_gaussian_sigma_um:.4g} µm, FWHM={result.misalignment_error_gaussian_fwhm_um:.4g} µm")
        lines.append(f"Effective mirror length: {result.effective_mirror_length_mm:.4g} mm\nEffective divergence width: {result.effective_divergence_urad:.4g} µrad{geometry}\nProfile: {item_name}")
        lines.append(f"Numerical quality: {result.numerical_quality}; rays={result.actual_ray_count:,}, pupil samples={result.actual_pupil_samples:,}, detector samples={result.actual_detector_samples:,}, samples/FWHM={result.samples_per_fwhm:.2f}")
        lines.append(f"Captured power: ideal={result.ideal_captured_power:.1%}, error={result.error_captured_power:.1%}, misalignment={result.misalignment_captured_power:.1%}, combined={result.misalignment_error_captured_power:.1%}")
        if result.warning_text:
            lines.append(result.warning_text)
        self.sim_summary.set("\n".join(lines))
        self.status.set(f"Completed {result.method} simulation")

    def save_calculated_profiles(self) -> None:
        if self.last_simulation_result is None:
            messagebox.showerror("MirrorSuite", "Run a simulation before saving profiles", parent=self)
            return
        path = filedialog.asksaveasfilename(
            title="Save calculated profiles",
            defaultextension=".h5",
            filetypes=[("HDF5 data", "*.h5 *.hdf5 *.hdf"), ("CSV data", "*.csv"), ("Text data", "*.txt *.dat")],
            initialfile="focal_profiles.h5",
        )
        if path:
            self._run(lambda: save_simulation_result(self.last_simulation_result, path))

    def _selected(self) -> Dataset:
        if not self.current or self.current not in self.datasets:
            raise ValueError("Select a dataset first")
        return self.datasets[self.current]

    def _add(self, dataset: Dataset, select: bool = True) -> str:
        name = dataset.name
        suffix = 2
        while name in self.datasets:
            name = f"{dataset.name}_{suffix}"
            suffix += 1
        dataset.name = name
        self.datasets[name] = dataset
        self.selector["values"] = list(self.datasets)
        if select:
            self._clear_ellipse_fit_state()
            self.selector.set(name)
            self.current = name
            self.current_name.set(name)
            self._sync_simulation_units(dataset)
            self._set_main_plot_defaults(dataset)
            self.plot_current()
        return name

    def _run(self, action) -> None:
        try:
            action()
        except Exception as error:
            messagebox.showerror("MirrorSuite", str(error), parent=self)

    def open_surface(self) -> None:
        path = filedialog.askopenfilename(title="Open surface profile", filetypes=[("Surface data", "*.dat *.txt"), ("All files", "*.*")])
        if path:
            self._run(lambda: self._add(read_surface(path)))

    @staticmethod
    def _parse_number_text(text: str) -> list:
        values = []
        for token in text.replace(",", " ").split():
            values.append(float(token))
        return values

    @staticmethod
    def _parse_matrix_text(text: str) -> list:
        rows = []
        for line in text.strip().splitlines():
            if line.strip():
                rows.append([float(token) for token in line.replace(",", " ").split()])
        if not rows or len({len(row) for row in rows}) != 1:
            raise ValueError("2D data must be a nonempty rectangular table")
        return rows

    def _paste_text_box(self, parent, width: int = 18, height: int = 18) -> tk.Text:
        frame = ttk.Frame(parent)
        frame.pack(side="left", fill="both", expand=True)
        text = tk.Text(frame, width=width, height=height, wrap="none", undo=True)
        vertical = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=text.xview)
        text.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        text.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        return text

    def paste_1d_dialog(self) -> None:
        window = tk.Toplevel(self)
        window.title("Paste 1D profile")
        window.geometry("620x620")
        window.transient(self)
        window.grab_set()
        ttk.Label(window, text="Paste each Excel column into its own box. One X value is treated as pixel size.").pack(anchor="w", padx=12, pady=(10, 5))
        table = ttk.Frame(window)
        table.pack(fill="both", expand=True, padx=12)
        x_column = ttk.Frame(table)
        x_column.pack(side="left", fill="both", expand=True, padx=(0, 3))
        value_column = ttk.Frame(table)
        value_column.pack(side="left", fill="both", expand=True, padx=(3, 0))
        ttk.Label(x_column, text="X coordinate or pixel size", anchor="center").pack(fill="x")
        ttk.Label(value_column, text="Height / slope", anchor="center").pack(fill="x")
        x_text = self._paste_text_box(x_column, width=22)
        value_text = self._paste_text_box(value_column, width=22)
        settings = ttk.Frame(window)
        settings.pack(fill="x", padx=12, pady=8)
        name = tk.StringVar(value="pasted_profile")
        kind = tk.StringVar(value="height")
        x_unit = tk.StringVar(value="mm")
        value_unit = tk.StringVar(value="nm")
        for column, (label, variable) in enumerate((("Name", name), ("Type", kind), ("X unit", x_unit), ("Value unit", value_unit))):
            ttk.Label(settings, text=label).grid(row=0, column=column, padx=3)
            widget = ttk.Combobox(settings, textvariable=variable, values=("height", "slope"), state="readonly", width=10) if label == "Type" else ttk.Entry(settings, textvariable=variable, width=14)
            widget.grid(row=1, column=column, padx=3, sticky="ew")
            settings.columnconfigure(column, weight=1)

        def create() -> None:
            try:
                x_lines = [line for line in x_text.get("1.0", "end").splitlines() if line.strip()]
                value_lines = [line for line in value_text.get("1.0", "end").splitlines() if line.strip()]
                rows = []
                if not value_lines and any("\t" in line for line in x_lines):
                    for line in x_lines:
                        fields = line.split("\t")
                        if len(fields) >= 2:
                            rows.append((fields[0].strip() or None, fields[1].strip() or None))
                else:
                    x_values = [line.strip() for line in x_lines]
                    values = [line.strip() for line in value_lines]
                    if len(x_values) == 1:
                        rows = [(x_values[0], values[0])] + [(None, value) for value in values[1:]] if values else []
                    elif len(x_values) == len(values):
                        rows = list(zip(x_values, values))
                    else:
                        raise ValueError("X must contain one pixel size or the same number of rows as height/slope")
                profile = profile_from_pasted_table(rows, name.get(), x_unit.get(), value_unit.get(), kind.get())
            except Exception as error:
                messagebox.showerror("MirrorSuite", str(error), parent=window)
                return
            window.destroy()
            self._add(profile)

        ttk.Button(window, text="Create profile", command=create).pack(pady=(0, 12))

    def paste_2d_dialog(self) -> None:
        window = tk.Toplevel(self)
        window.title("Paste 2D surface")
        window.geometry("900x650")
        window.transient(self)
        window.grab_set()
        ttk.Label(window, text="Paste X/Y coordinates, or one value as pixel size. Paste the rectangular Z matrix at right.").pack(anchor="w", padx=12, pady=(10, 5))
        table = ttk.Frame(window)
        table.pack(fill="both", expand=True, padx=12)
        columns = []
        for label, width in (("X coordinates / pixel size", 16), ("Y coordinates / pixel size", 16), ("2D height / slope data", 45)):
            column = ttk.Frame(table)
            column.pack(side="left", fill="both", expand=True, padx=3)
            ttk.Label(column, text=label, anchor="center").pack(fill="x")
            columns.append(self._paste_text_box(column, width=width))
        x_text, y_text, z_text = columns
        settings = ttk.Frame(window)
        settings.pack(fill="x", padx=12, pady=8)
        variables = [tk.StringVar(value=value) for value in ("pasted_surface", "mm", "mm", "nm")]
        for column, (label, variable) in enumerate(zip(("Name", "X unit", "Y unit", "Value unit"), variables)):
            ttk.Label(settings, text=label).grid(row=0, column=column, padx=3)
            ttk.Entry(settings, textvariable=variable, width=15).grid(row=1, column=column, padx=3, sticky="ew")
            settings.columnconfigure(column, weight=1)

        def create() -> None:
            try:
                surface = surface_from_pasted_data(self._parse_number_text(x_text.get("1.0", "end")), self._parse_number_text(y_text.get("1.0", "end")), self._parse_matrix_text(z_text.get("1.0", "end")), variables[0].get(), variables[1].get(), variables[2].get(), variables[3].get())
            except Exception as error:
                messagebox.showerror("MirrorSuite", str(error), parent=window)
                return
            window.destroy()
            self._add(surface)

        ttk.Button(window, text="Create surface", command=create).pack(pady=(0, 12))

    def open_dataset(self) -> None:
        path = filedialog.askopenfilename(
            title="Load profile or surface",
            filetypes=[
                ("Supported data", "*.csv *.txt *.dat *.tsv *.xlsx *.h5 *.hdf5 *.hdf *.tif *.tiff"),
                ("Excel workbooks", "*.xlsx"),
                ("Text data", "*.csv *.txt *.dat *.tsv"),
                ("HDF data", "*.h5 *.hdf5 *.hdf"),
                ("TIFF images", "*.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if path:
            if Path(path).suffix.lower() == ".xlsx":
                self.status.set(f"Inspecting {Path(path).name}…")
                self.jobs.submit(
                    lambda token, report: self._load_excel_columns_job(token, report, path),
                    on_success=lambda columns: self.open_excel_profile(path, columns),
                    on_error=self._background_error,
                    on_cancelled=lambda: self.status.set("Excel inspection cancelled"),
                )
                return
            self.status.set(f"Loading {Path(path).name}…")
            self.jobs.submit(
                lambda token, report: self._load_datasets_job(token, report, path),
                on_success=lambda datasets: self._display_loaded_datasets(path, datasets),
                on_error=self._background_error,
                on_cancelled=lambda: self.status.set("Data loading cancelled"),
            )

    @staticmethod
    def _load_datasets_job(token, report, path):
        report(0.05)
        token.raise_if_cancelled()
        datasets = load_datasets(path)
        token.raise_if_cancelled()
        report(1.0)
        return datasets

    @staticmethod
    def _load_excel_columns_job(token, report, path):
        report(0.05)
        token.raise_if_cancelled()
        columns = inspect_excel_columns(path)
        token.raise_if_cancelled()
        report(1.0)
        return columns

    def _display_loaded_datasets(self, path: str, datasets) -> None:
        for dataset in datasets[:-1]:
            self._add(dataset, select=False)
        if datasets:
            self._add(datasets[-1])
        self.status.set(f"Loaded {len(datasets)} dataset(s) from {Path(path).name}")

    def open_excel_profile(self, path: str, columns_by_sheet=None) -> None:
        if columns_by_sheet is None:
            columns_by_sheet = inspect_excel_columns(path)
        if not columns_by_sheet:
            raise ValueError("No worksheet contains at least two numeric columns")
        window = tk.Toplevel(self)
        window.title("Import Excel profile")
        window.geometry("640x390")
        window.transient(self)
        window.grab_set()
        sheet_var = tk.StringVar(value=next(iter(columns_by_sheet)))
        x_var = tk.StringVar()
        height_var = tk.StringVar()
        x_factor = tk.StringVar(value="1")
        height_factor = tk.StringVar(value="1")
        x_unit = tk.StringVar(value="mm")
        height_unit = tk.StringVar(value="mm")
        name_var = tk.StringVar(value=Path(path).stem)
        frame = ttk.Frame(window, padding=14)
        frame.pack(fill="both", expand=True)

        def row(label: str, widget, index: int) -> None:
            ttk.Label(frame, text=label).grid(row=index, column=0, sticky="w", padx=(0, 12), pady=5)
            widget.grid(row=index, column=1, sticky="ew", pady=5)

        sheet_box = ttk.Combobox(frame, textvariable=sheet_var, values=list(columns_by_sheet), state="readonly")
        x_box = ttk.Combobox(frame, textvariable=x_var, state="readonly")
        height_box = ttk.Combobox(frame, textvariable=height_var, state="readonly")

        def update_columns(event=None) -> None:
            columns = columns_by_sheet[sheet_var.get()]
            names = [column.display_name for column in columns]
            x_box["values"] = names
            height_box["values"] = names
            x_var.set(names[0])
            height_var.set(names[1] if len(names) > 1 else names[0])

        sheet_box.bind("<<ComboboxSelected>>", update_columns)
        row("Worksheet", sheet_box, 0)
        row("X-coordinate column", x_box, 1)
        row("Height column", height_box, 2)
        row("X conversion factor", ttk.Entry(frame, textvariable=x_factor), 3)
        row("Height conversion factor", ttk.Entry(frame, textvariable=height_factor), 4)
        row("Target X unit", ttk.Entry(frame, textvariable=x_unit), 5)
        row("Target height unit", ttk.Entry(frame, textvariable=height_unit), 6)
        row("Dataset name", ttk.Entry(frame, textvariable=name_var), 7)
        frame.columnconfigure(1, weight=1)
        update_columns()

        def accept() -> None:
            columns = columns_by_sheet[sheet_var.get()]
            by_display = {column.display_name: column for column in columns}
            if x_var.get() == height_var.get():
                messagebox.showerror("MirrorSuite", "Select different X and height columns", parent=window)
                return
            try:
                profile = load_excel_profile(path, sheet_var.get(), by_display[x_var.get()].index, by_display[height_var.get()].index, float(x_factor.get()), float(height_factor.get()), x_unit.get(), height_unit.get(), name_var.get())
            except Exception as error:
                messagebox.showerror("MirrorSuite", str(error), parent=window)
                return
            window.destroy()
            self._add(profile)
            self.status.set(f"Loaded {profile.name}")

        buttons = ttk.Frame(frame)
        buttons.grid(row=8, column=0, columnspan=2, pady=(14, 0))
        ttk.Button(buttons, text="Cancel", command=window.destroy).pack(side="left")
        ttk.Button(buttons, text="Import", command=accept).pack(side="left", padx=(8, 0))
        window.wait_window()

    def open_legacy_surface(self) -> None:
        path = filedialog.askopenfilename(title="Open legacy surface profile", filetypes=[("Surface data", "*.dat *.txt"), ("All files", "*.*")])
        if path:
            self._run(lambda: self._add(read_surface_legacy(path)))

    def save_selected(self) -> None:
        def action() -> None:
            item = self._selected()
            path = filedialog.asksaveasfilename(initialfile=f"{item.name}.dat", defaultextension=".dat")
            if path:
                write_surface(item, path) if isinstance(item, Surface) else write_profile(item, path)
                self.status.set(f"Saved {Path(path).name}")
        self._run(action)

    def select_dataset(self, event=None) -> None:
        self._clear_ellipse_fit_state()
        self.current = self.selector.get()
        self.current_name.set(self.current)
        selected = self._selected()
        self._sync_simulation_units(selected)
        self._set_main_plot_defaults(selected)
        self.plot_current()

    def _clear_ellipse_fit_state(self) -> None:
        self.ellipse_fit_result = None
        self.ellipse_fit_source_name = None
        self.ellipse_result_text.set("")

    def _sync_simulation_units(self, dataset: Dataset) -> None:
        if hasattr(self, "profile_type"):
            is_profile = isinstance(dataset, Profile)
            self.profile_type.set(dataset.kind if is_profile and dataset.kind in ("height", "slope", "profile", "psd") else "profile")
            self.profile_coordinate_unit.set(dataset.coordinate_unit if is_profile else "")
            self.profile_value_unit.set(dataset.value_unit if is_profile else "")
        if isinstance(dataset, Profile) and hasattr(self, "profile_type"):
            if dataset.kind in ("height", "slope"):
                self.fit_range_min.set(f"{dataset.coordinates[0]:.9g}")
                self.fit_range_max.set(f"{dataset.coordinates[-1]:.9g}")
                unit = dataset.coordinate_unit or "profile units"
                self.fit_range_unit.set(f"Range endpoints in {unit}")
            if dataset.kind != "psd":
                self.crop_range_min.set(f"{dataset.coordinates[0]:.9g}")
                self.crop_range_max.set(f"{dataset.coordinates[-1]:.9g}")
                unit = dataset.coordinate_unit or "profile units"
                self.crop_range_unit.set(f"Range endpoints in {unit}")
                spacings = np.diff(dataset.coordinates)
                if spacings.size and np.allclose(spacings, np.mean(spacings), rtol=1e-6, atol=np.finfo(float).eps * max(1.0, abs(float(np.mean(spacings))))):
                    self.profile_pixel_size.set(f"{float(np.mean(spacings)):.9g}")
                else:
                    self.profile_pixel_size.set("")
        if hasattr(self, "sim_coordinate_unit"):
            is_simulation_profile = isinstance(dataset, Profile) and dataset.kind != "psd"
            self.sim_coordinate_unit.set(dataset.coordinate_unit if is_simulation_profile else "")
            self.sim_value_unit.set(dataset.value_unit if is_simulation_profile else "")
            self.sim_input_kind.set(dataset.kind if is_simulation_profile and dataset.kind in ("height", "slope") else "height")
            self._invalidate_simulation_result()

    def apply_profile_metadata(self) -> None:
        def action() -> None:
            item = self._selected()
            if not isinstance(item, Profile):
                raise ValueError("Select a 1D profile")
            coordinate_unit = self.profile_coordinate_unit.get().strip()
            value_unit = self.profile_value_unit.get().strip()
            if not coordinate_unit or not value_unit:
                raise ValueError("Enter both coordinate and value units")
            item.kind = self.profile_type.get()
            item.coordinate_unit = coordinate_unit
            item.value_unit = value_unit
            self._sync_simulation_units(item)
            self.plot_current()
            self.status.set(f"Updated metadata for {item.name}")
            self._save_analysis_configuration()
        self._run(action)

    def export_selected_okona_height(self) -> None:
        item = self._selected()
        if not isinstance(item, Profile) or item.kind != "height":
            raise ValueError("Select a profile tagged as height")
        path = filedialog.asksaveasfilename(title="Export OKONA height profile", defaultextension=".txt", filetypes=[("Text data", "*.txt")], initialfile=f"{item.name}_okona.txt")
        if path:
            self._run(lambda: export_okona_height(item, path))

    def export_selected_okona_psd(self) -> None:
        item = self._selected()
        if not isinstance(item, Profile) or item.kind != "psd":
            raise ValueError("Select a profile tagged as psd")
        path = filedialog.asksaveasfilename(title="Export OKONA PSD", defaultextension=".txt", filetypes=[("Text data", "*.txt")], initialfile=f"{item.name}_okona.txt")
        if path:
            self._run(lambda: export_okona_psd(item, path))

    def crop_selected_profile(self) -> None:
        item = self._selected()
        if not isinstance(item, Profile):
            raise ValueError("Select a 1D profile to crop")
        cropped = crop_profile(item, float(self.crop_range_min.get()), float(self.crop_range_max.get()))
        self._add(cropped)
        self._save_analysis_configuration()

    def assign_selected_pixel_size(self) -> None:
        item = self._selected()
        if not isinstance(item, Profile):
            raise ValueError("Select a 1D profile")
        reassigned = assign_profile_pixel_size(item, float(self.profile_pixel_size.get()))
        self._add(reassigned)
        self._save_analysis_configuration()

    def centralize_selected_profile(self) -> None:
        item = self._selected()
        if not isinstance(item, Profile):
            raise ValueError("Select a 1D profile")
        self._add(centralize_profile_coordinates(item))

    def scale_selected_profile_values(self) -> None:
        item = self._selected()
        if not isinstance(item, Profile):
            raise ValueError("Select a 1D profile")
        self._add(scale_profile_values(item, float(self.profile_value_scale.get())))
        self._save_analysis_configuration()

    def convert_selected_psd_to_frequency(self) -> None:
        item = self._selected()
        if not isinstance(item, Profile):
            raise ValueError("Select a 1D PSD profile")
        self._add(psd_wavelength_to_frequency(item))

    def convert_selected_psd_to_wavelength(self) -> None:
        item = self._selected()
        if not isinstance(item, Profile):
            raise ValueError("Select a 1D PSD profile")
        self._add(psd_frequency_to_wavelength(item))

    def plot_current(self) -> None:
        def action() -> None:
            item = self._selected()
            for extra_axis in self.figure.axes[1:]:
                self.figure.delaxes(extra_axis)
            self.axis.clear()
            if isinstance(item, Surface):
                mesh = self.axis.pcolormesh(item.y, item.x, np.ma.masked_invalid(item.z), shading="auto", cmap="viridis")
                self.axis.set(xlabel="Y", ylabel="X", title=item.name)
                self.figure.colorbar(mesh, ax=self.axis, label="Height")
            else:
                visible = self._axis_scale_mask(item.coordinates, item.values, self.plot_x_log.get(), self.plot_y_log.get())
                if np.count_nonzero(visible) < 2:
                    raise ValueError("Selected log scale requires at least two positive data points")
                if item.kind == "psd":
                    self.axis.plot(item.coordinates[visible], item.values[visible], linewidth=1.4)
                    x_label = "Spatial frequency" + (f" ({item.coordinate_unit})" if item.coordinate_unit else "")
                    quantity = item.source_kind.capitalize() if item.source_kind in ("height", "slope") else ""
                    y_label = f"{quantity + ' ' if quantity else ''}PSD" + (f" ({item.value_unit})" if item.value_unit else "")
                else:
                    self.axis.plot(item.coordinates[visible], item.values[visible], linewidth=1.4)
                    if self.ellipse_fit_result is not None and self.current == self.ellipse_fit_source_name:
                        result = self.ellipse_fit_result
                        visible = (result.fitted_profile.coordinates >= result.range_min) & (result.fitted_profile.coordinates <= result.range_max)
                        self.axis.plot(result.fitted_profile.coordinates[visible], result.fitted_profile.values[visible], "--", linewidth=2, label="Ellipse fit")
                        self.axis.axvspan(result.range_min, result.range_max, color="tab:orange", alpha=0.06)
                        self.axis.legend()
                    if item.kind == "strehl_study":
                        x_label = "RMS error" + (f" ({item.coordinate_unit})" if item.coordinate_unit else "")
                        y_label = "Strehl ratio"
                    else:
                        x_label = "Coordinate" + (f" ({item.coordinate_unit})" if item.coordinate_unit else "")
                        quantity = item.kind.capitalize() if item.kind in ("height", "slope") else "Value"
                        y_label = quantity + (f" ({item.value_unit})" if item.value_unit else "")
                self.axis.set(xlabel=x_label, ylabel=y_label, title=item.name)
                self.axis.grid(True, alpha=0.25)
            self._set_axis_scales(self.axis, self.plot_x_log.get(), self.plot_y_log.get())
            self.canvas.draw_idle()
            self.status.set(f"Viewing {item.name}")
        self._run(action)

    def fit_ellipse(self) -> None:
        item = self._selected()
        if not isinstance(item, Profile) or item.kind not in ("height", "slope"):
            raise ValueError("Select a profile tagged as height or slope")
        if not item.coordinate_unit or not item.value_unit:
            raise ValueError("Apply coordinate and value units before ellipse fitting")
        arguments = (
            item, float(self.fit_p.get()), float(self.fit_q.get()), float(self.fit_theta.get()),
            self.fit_fix_p.get(), self.fit_fix_q.get(), self.fit_fix_theta.get(),
            float(self.fit_range_min.get()), float(self.fit_range_max.get()), float(self.fit_xc_limit.get()),
        )
        self.status.set("Fitting ellipse…")
        self.jobs.submit(
            lambda token, report: self._calculate_ellipse_job(token, report, arguments),
            on_success=lambda result: self._display_ellipse_fit(item, result),
            on_error=self._background_error,
            on_cancelled=lambda: self.status.set("Ellipse fit cancelled"),
        )

    @staticmethod
    def _calculate_ellipse_job(token, report, arguments):
        report(0.05)
        token.raise_if_cancelled()
        result = fit_ellipse_profile(*arguments)
        token.raise_if_cancelled()
        report(1.0)
        return result

    def _display_ellipse_fit(self, item: Profile, result: EllipseFitResult) -> None:
        self._add(result.residual_profile, select=False)
        self.ellipse_fit_result = result
        self.ellipse_fit_source_name = item.name
        fixed = ", ".join(name for name, value in (("p", result.fixed_p), ("q", result.fixed_q), ("θ", result.fixed_theta)) if value) or "none"
        self.ellipse_result_text.set(
            f"Ellipse fit ({item.kind}) — p={result.p_m:.9g} m, q={result.q_m:.9g} m, θ={result.theta_mrad:.9g} mrad\n"
            f"Range={result.range_min:.9g} to {result.range_max:.9g} {item.coordinate_unit}; N={result.sample_count}; fixed: {fixed}\n"
            f"Residual RMS={result.residual_rms:.6g} {item.value_unit}; PV={result.residual_pv:.6g} {item.value_unit}; "
            f"xc={result.xc_m:.6g} m; evaluations={result.evaluations}; success={result.success}"
        )
        self.fit_p.set(f"{result.p_m:.12g}")
        self.fit_q.set(f"{result.q_m:.12g}")
        self.fit_theta.set(f"{result.theta_mrad:.12g}")
        self.plot_current()
        self.status.set(f"Ellipse fit complete; residual saved as {result.residual_profile.name}")
        self._save_analysis_configuration()

    def remove_profile_polynomials(self) -> None:
        source = self._selected()
        if not isinstance(source, Profile) or source.kind == "psd":
            raise ValueError("Select a non-PSD 1D profile")
        text = self.fit_polynomial_orders.get().strip()
        if not text:
            raise ValueError("Enter one or more polynomial orders, for example 1,2,3")
        try:
            orders = [int(value.strip()) for value in text.split(",") if value.strip()]
        except ValueError as error:
            raise ValueError("Polynomial orders must be comma-separated integers") from error
        if not orders or any(order < 0 for order in orders):
            raise ValueError("Polynomial orders must be nonnegative integers")
        created = []
        for order in dict.fromkeys(orders):
            residual = remove_polynomial_profile(source, order)
            created.append(self._add(residual, select=False))
        self.selector["values"] = list(self.datasets)
        self.status.set(f"Created polynomial-removed residuals: {', '.join(created)}")
        self._save_analysis_configuration()

    def extract(self) -> None:
        def action() -> None:
            item = self._selected()
            if not isinstance(item, Surface):
                raise ValueError("Line extraction requires a 2D surface")
            profiles = extract_profiles(item, float(self.x_location.get()), float(self.y_location.get()))
            for profile in profiles:
                self._add(profile)
        self._run(action)

    def integrate(self, axis: str) -> None:
        def action() -> None:
            item = self._selected()
            if not isinstance(item, Surface):
                raise ValueError("Integration requires a 2D surface")
            self._add(integrate_surface(item, axis))
        self._run(action)

    def analyze(self) -> None:
        def action() -> None:
            item = self._selected()
            if isinstance(item, Profile):
                if item.kind == "height":
                    slope = height_to_slope_profile(item)
                    text = f"RMS height: {rms_profile_values(item):.6g} {item.value_unit}\nRMS slope: {rms_profile_values(slope):.6g} {slope.value_unit}"
                elif item.kind == "slope":
                    height = slope_to_height_profile(item)
                    text = f"RMS slope: {rms_profile_values(item):.6g} {item.value_unit}\nDerived RMS height: {rms_profile_values(height):.6g} {height.value_unit}"
                else:
                    raise ValueError("RMS analysis requires a tagged height or slope profile")
            else:
                stats = surface_statistics(item)
                text = f"RMS height: {stats['rms_height']:.6g}\nMean RMS slope X: {stats['rms_slope_x']:.6g} rad\nMean RMS slope Y: {stats['rms_slope_y']:.6g} rad"
            messagebox.showinfo("Surface statistics", text, parent=self)
        self._run(action)

    def smooth_profile(self) -> None:
        def action() -> None:
            item = self._selected()
            if not isinstance(item, Profile) or item.kind not in ("height", "slope", "profile"):
                raise ValueError("Select a 1D height-error or slope-error profile")
            profile = gaussian_smooth_profile(item, float(self.gaussian_sigma.get()))
            if profile.kind == "profile":
                profile.kind = self.sim_input_kind.get()
                profile.coordinate_unit = profile.coordinate_unit or self.sim_coordinate_unit.get().strip()
                profile.value_unit = profile.value_unit or self.sim_value_unit.get().strip()
            self._add(profile)
            self._save_analysis_configuration()
        self._run(action)

    def resample_uniform(self) -> None:
        def action() -> None:
            item = self._selected()
            if not isinstance(item, Profile) or item.kind == "psd":
                raise ValueError("Select a 1D profile")
            self._add(resample_uniform_profile(item))
        self._run(action)

    def height_to_slope(self) -> None:
        def action() -> None:
            item = self._selected()
            if not isinstance(item, Profile) or item.kind not in ("height", "profile"):
                raise ValueError("Select a 1D height-error profile")
            profile = height_to_slope_profile(item, item.coordinate_unit or self.sim_coordinate_unit.get(), item.value_unit or self.sim_value_unit.get())
            self._add(profile)
        self._run(action)

    def slope_to_height(self) -> None:
        def action() -> None:
            item = self._selected()
            if not isinstance(item, Profile) or item.kind not in ("slope", "profile"):
                raise ValueError("Select a 1D slope-error profile")
            profile = slope_to_height_profile(item, item.coordinate_unit or self.sim_coordinate_unit.get(), item.value_unit or self.sim_value_unit.get())
            self._add(profile)
        self._run(action)

    def make_psd(self) -> None:
        def action() -> None:
            item = self._selected()
            if not isinstance(item, Profile) or item.kind not in ("height", "slope", "profile"):
                raise ValueError("PSD calculation requires a height or slope profile")
            self._add(calculate_psd(item))
        self._run(action)

    def fit_psd(self) -> None:
        def action() -> None:
            item = self._selected()
            if not isinstance(item, Profile) or item.kind not in ("height", "slope", "profile", "psd"):
                raise ValueError("Select a 1D profile or PSD")
            psd = item if item.kind == "psd" else calculate_psd(item)
            if item.kind != "psd":
                self._add(psd)
            slope, intercept = psd_log_fit(psd)
            visible = (psd.coordinates > 0) & (psd.values > 0)
            frequencies = psd.coordinates[visible]
            fitted = np.exp(intercept) * frequencies**slope
            for extra_axis in self.figure.axes[1:]:
                self.figure.delaxes(extra_axis)
            self.axis.clear()
            quantity = psd.source_kind.capitalize() if psd.source_kind in ("height", "slope") else ""
            self.axis.loglog(frequencies, psd.values[visible], linewidth=1.4, label=f"{quantity + ' ' if quantity else ''}PSD")
            self.axis.loglog(frequencies, fitted, "--", linewidth=2, label=f"Fit: slope = {slope:.6g}")
            x_label = "Spatial frequency" + (f" ({psd.coordinate_unit})" if psd.coordinate_unit else "")
            y_label = "PSD" + (f" ({psd.value_unit})" if psd.value_unit else "")
            self.axis.set(xlabel=x_label, ylabel=y_label, title=psd.name)
            self.axis.grid(True, which="both", alpha=0.25)
            self.axis.legend()
            self.canvas.draw_idle()
            self.status.set(f"{quantity + '-' if quantity else ''}PSD log-log exponent: {slope:.6g}")
        self._run(action)

    def _dialog(self, title: str, fields) -> Optional[dict]:
        window = tk.Toplevel(self)
        window.title(title)
        window.transient(self)
        window.grab_set()
        entries = {}
        for index, (key, label, default, choices) in enumerate(fields):
            ttk.Label(window, text=label).grid(row=index, column=0, sticky="w", padx=12, pady=5)
            if choices:
                widget = ttk.Combobox(window, values=choices, state="readonly")
                widget.set(default)
            else:
                widget = ttk.Entry(window)
                widget.insert(0, default)
            widget.grid(row=index, column=1, sticky="ew", padx=12, pady=5)
            entries[key] = widget
        result = {}
        def accept() -> None:
            result.update({key: widget.get() for key, widget in entries.items()})
            window.destroy()
        buttons = ttk.Frame(window)
        buttons.grid(row=len(fields), column=0, columnspan=2, pady=12)
        ttk.Button(buttons, text="Cancel", command=window.destroy).pack(side="left")
        ttk.Button(buttons, text="Run", command=accept).pack(side="left", padx=(8, 0))
        window.columnconfigure(1, weight=1)
        window.wait_window()
        return result or None

    def strehl_dialog(self) -> None:
        values = self._dialog("Strehl ratio", [("energy", "Photon energy (keV)", "10", None), ("grazing", "Grazing angle (mrad)", "3", None), ("image", "Image angle (µrad)", "1", None)])
        if values:
            def action() -> None:
                item = self._selected()
                if not isinstance(item, Profile) or item.kind != "psd":
                    raise ValueError("Select a height PSD")
                ratio, width = strehl_ratio(item, float(values["energy"]), float(values["grazing"]), float(values["image"]))
                messagebox.showinfo("Strehl ratio", f"W: {width:.6g} mm\nStrehl ratio: {ratio:.6g}", parent=self)
            self._run(action)

    def study_dialog(self) -> None:
        values = self._dialog("Strehl error study", [("kind", "Error type", "height", ("height", "slope")), ("minimum", "Minimum (nm or µrad)", "0", None), ("maximum", "Maximum (nm or µrad)", "10", None), ("step", "Step (nm or µrad)", "1", None), ("energy", "Photon energy (keV)", "10", None), ("grazing", "Grazing angle (mrad)", "3", None), ("image", "Image angle (µrad)", "1", None)])
        if values:
            def action() -> None:
                item = self._selected()
                if not isinstance(item, Profile) or item.kind not in ("height", "slope"):
                    raise ValueError("Select a tagged height or slope profile")
                result = strehl_study(item, values["kind"], float(values["minimum"]), float(values["maximum"]), float(values["step"]), float(values["energy"]), float(values["grazing"]), float(values["image"]))
                self._add(result)
            self._run(action)

    def synthesis_dialog(self, axis: Optional[str]) -> None:
        fields = [("name", "Name", "mirror", None), ("kind", "Profile type", "height", ("height", "slope")), ("coordinate_unit", "Coordinate unit", "mm", None), ("value_unit", "Value unit", "nm", None), ("error", "RMS target (value unit)", "1", None), ("slope", "PSD log-log slope", "-3", None), ("points", "Points", "2000", None), ("spacing", "Spacing (coordinate unit)", "0.1", None), ("fmin", "Minimum harmonic", "1", None), ("fmax", "Maximum harmonic", "100", None), ("seed", "Random seed", "0.1", None)]
        if axis:
            fields.extend([("flat_points", "Flat-axis points", "5", None), ("extent", "Flat-axis extent", "10", None)])
        values = self._dialog("Create synthetic surface", fields)
        if values:
            def action() -> None:
                profile = synthesize_profile(values["name"], values["kind"], float(values["error"]), float(values["slope"]), int(values["points"]), float(values["spacing"]), int(values["fmin"]), int(values["fmax"]), float(values["seed"]), values["coordinate_unit"], values["value_unit"])
                result = profile_to_surface(profile, int(values["flat_points"]), float(values["extent"]), axis) if axis else profile
                self._add(result)
            self._run(action)


def main() -> None:
    MirrorSuiteApp().mainloop()


if __name__ == "__main__":
    main()
