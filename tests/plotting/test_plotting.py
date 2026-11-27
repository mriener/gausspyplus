"""Tests for the plotting module (plotting/plotting.py)."""

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits

from gausspyplus.decomposition.gaussian_functions import single_component_gaussian_model
from gausspyplus.definitions.definitions import Spectrum as SpectrumTuple
from gausspyplus.definitions.model import Model
from gausspyplus.definitions.spectrum import Spectrum
from gausspyplus.plotting.plotting import (
    Data,
    Figure,
    _data_contains_only_nans,
    _get_grid_layout,
    _get_list_indices,
    _get_path_to_plots,
    _get_positions_from,
    _get_title,
    _pickle_load_file,
    _plot_individual_components,
    _plot_signal_ranges,
    get_points_for_colormap,
    plot_fit_stages,
    plot_spectra,
    shiftedColorMap,
)
from tests.helpers import LINE_FWHM, LINE_MEAN, LINE_N_CHANNELS, dump_pickle

N_CHANNELS = LINE_N_CHANNELS
RMS_NOISE = 0.1
LINE_AMP = 0.5  # half the amplitude of the shared synthetic line
#  the per-figure capacity must be given explicitly: the dataclass default of
#  the max_rows_per_figure field is not a usable value
MAX_ROWS_PER_FIGURE = 50


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _line_spectrum_values(n_channels=N_CHANNELS, amp=LINE_AMP, fwhm=LINE_FWHM, mean=LINE_MEAN):
    """Intensity values of a single Gaussian line on the default channel grid."""
    channels = np.arange(n_channels, dtype=float)
    return single_component_gaussian_model(amp, fwhm, mean, channels)


def _training_set_dict(n_spectra=3, with_index=True, with_signal_ranges=False):
    """Training-set dictionary in the format read by the plotting module."""
    values = _line_spectrum_values()
    data = {
        "x_values": np.arange(N_CHANNELS, dtype=float),
        "data_list": [values.copy() for _ in range(n_spectra)],
        "error": [[RMS_NOISE] for _ in range(n_spectra)],
        "amplitudes": [[LINE_AMP] for _ in range(n_spectra)],
        "fwhms": [[LINE_FWHM] for _ in range(n_spectra)],
        "means": [[LINE_MEAN] for _ in range(n_spectra)],
        "best_fit_rchi2": [1.0 for _ in range(n_spectra)],
    }
    if with_index:
        data["index"] = list(range(n_spectra))
        data["location"] = [(i, 0) for i in range(n_spectra)]
    if with_signal_ranges:
        data["signal_ranges"] = [np.array([[10, 20]]) for _ in range(n_spectra)]
        data["noise_spike_intervals"] = [None for _ in range(n_spectra)]
    return data


def _decomposition_dict(n_spectra=3):
    """Decomposition-results dictionary in the format read by the plotting module."""
    return {
        "amplitudes_fit": [[LINE_AMP] for _ in range(n_spectra)],
        "fwhms_fit": [[LINE_FWHM] for _ in range(n_spectra)],
        "means_fit": [[LINE_MEAN] for _ in range(n_spectra)],
        "best_fit_rchi2": [0.9 for _ in range(n_spectra)],
    }


#  spectral header of a synthetic data cube: velocities from 1 km/s in 0.1 km/s steps
HEADER = {
    "CTYPE1": "RA",
    "CTYPE2": "DEC",
    "CTYPE3": "VRAD",
    "CUNIT3": "m/s",
    "CRVAL3": 1000.0,
    "CDELT3": 100.0,
    "CRPIX3": 1.0,
    "NAXIS3": N_CHANNELS,
    "BTYPE": "TEMP",
    "BUNIT": "K",
}


def test_get_points_for_colormap():
    """The colormap interval is asymmetric around the central value: the longer
    side of the value range covers the longer half of the colormap."""
    #  symmetric range: the colormap is used unchanged
    assert get_points_for_colormap(vmin=-1.0, vmax=1.0) == (0.0, 1.0)
    #  range extending further below the central value: the upper part shrinks
    np.testing.assert_allclose(get_points_for_colormap(vmin=-3.0, vmax=1.0), [0.0, 2 / 3])
    #  range extending further above the central value: the lower part shrinks
    np.testing.assert_allclose(get_points_for_colormap(vmin=-1.0, vmax=3.0), [1 / 3, 1.0])


@pytest.mark.xfail(
    reason="registering the shifted colormap passes an override_existing keyword "
    "that matplotlib removed in version 3.9, so the function raises TypeError on "
    "the supported matplotlib versions",
    strict=True,
)
def test_shifted_color_map():
    """The shifted colormap reproduces the base colors, with the base map's
    midpoint color moved to the given midpoint position."""
    base = matplotlib.colormaps["RdBu"]
    shifted = shiftedColorMap(base, start=0.0, midpoint=0.75, stop=1.0, name="shifted_test_cmap")

    assert isinstance(shifted, matplotlib.colors.LinearSegmentedColormap)
    assert shifted.name == "shifted_test_cmap"
    #  the endpoints carry the base colors at the interval boundaries
    np.testing.assert_allclose(shifted(0.0), base(0.0))
    np.testing.assert_allclose(shifted(1.0), base(1.0))
    #  the color at the shifted midpoint is the base color at the interval's midpoint
    np.testing.assert_allclose(shifted(0.75), base(0.5))


def test_pickle_load_file(tmp_path):
    """Files are loaded with the pickle protocol of the pipeline intermediates."""
    path = tmp_path / "data.pickle"
    dump_pickle({"a": 1.5, "b": [1, 2]}, path)

    assert _pickle_load_file(path) == {"a": 1.5, "b": [1, 2]}


def test_get_positions_from_pixel_range():
    """A pixel range yields ascending x positions and descending y positions."""
    pixel_range = {"x": [0, 3], "y": [0, 2]}

    np.testing.assert_array_equal(_get_positions_from(pixel_range, axis="x"), [0, 1, 2, 3])
    np.testing.assert_array_equal(_get_positions_from(pixel_range, axis="y"), [2, 1, 0])


@pytest.mark.xfail(
    reason="the position lookup on data locations passes the full (y, x) location tuple "
    "to numpy.arange instead of the selected coordinate, so computing the position "
    "range of a data cube raises TypeError",
    strict=True,
)
def test_get_positions_from_data_locations():
    """The x positions of a data cube span the range of its location entries."""
    data = {"location": [(2, 0), (0, 3), (1, 1)]}

    np.testing.assert_array_equal(_get_positions_from(data, axis="x"), [0, 1, 2, 3])


def test_get_grid_layout_none_branches():
    """Without a subcube, or without a pixel range, no grid layout is computed."""
    data = _training_set_dict()
    assert _get_grid_layout(data, subcube=False, pixel_range={"x": [0, 1], "y": [0, 1]}) is None
    assert _get_grid_layout(data, subcube=True, pixel_range=None) is None


@pytest.mark.xfail(
    reason="the grid layout of a subcube is computed from the data locations, whose "
    "position lookup passes a (y, x) location tuple to numpy.arange instead of the "
    "selected coordinate, so it raises TypeError",
    strict=True,
)
def test_get_grid_layout_subcube():
    """The grid layout of a subcube has one column per x position and one row
    per y position."""
    data = {"location": [(0, 0), (0, 1), (1, 0), (1, 1)]}

    assert _get_grid_layout(data, subcube=True, pixel_range={"x": [0, 1], "y": [0, 1]}) == [2, 2]


def test_data_contains_only_nans():
    """Without a nan_mask the answer is False; with one, it is True only where
    every channel of the location is masked."""
    nan_mask = np.zeros((1, 2, 2), dtype=bool)
    nan_mask[:, 0, 1] = True
    data = {"location": [(0, 0), (0, 1)], "nan_mask": nan_mask}

    assert not _data_contains_only_nans(data, 0)
    assert _data_contains_only_nans(data, 1)
    assert _data_contains_only_nans({"location": [(0, 0)]}, 0) is False


def test_get_list_indices_pixel_range():
    """With a pixel range the indices follow the row-major order of the pixel
    positions."""
    data = _training_set_dict(n_spectra=4)
    data["location"] = [(0, 0), (0, 1), (1, 0), (1, 1)]
    pixel_range = {"x": [0, 1], "y": [1, 1]}

    assert _get_list_indices(data, subcube=False, pixel_range=pixel_range) == [2, 3]


def test_get_list_indices_default():
    """By default all spectra are plotted, in index order, but None entries are
    skipped."""
    data = _training_set_dict(n_spectra=3)
    data["data_list"][1] = None

    assert _get_list_indices(data) == [0, 2]


def test_get_list_indices_explicit():
    """Explicit list indices are filtered by the same None-entry rule."""
    data = _training_set_dict(n_spectra=3)
    data["data_list"][2] = None

    assert _get_list_indices(data, list_indices=[0, 1, 2]) == [0, 1]


def test_get_list_indices_n_spectra():
    """A subsample of n_spectra is drawn with the fixed random seed; spectra
    whose location is completely masked are never sampled."""
    data = _training_set_dict(n_spectra=4)
    data["location"] = [(0, i) for i in range(4)]
    data["nan_mask"] = np.zeros((1, 1, 4), dtype=bool)
    data["nan_mask"][:, :, 1] = True

    indices = _get_list_indices(data, n_spectra=3)

    assert len(indices) == 3
    assert 1 not in indices
    #  the subsampling is seeded, so the order is the same on every run
    assert indices == _get_list_indices(data, n_spectra=3)


def test_get_title():
    """The title names the index and adds the data index, position, component
    count and reduced chi-squared when they are available; an index that
    matches the data index is not repeated."""
    assert _get_title(SpectrumTuple(position_yx=(None, None)), 5) == "Idx=5"
    spectrum = SpectrumTuple(index=0, position_yx=(3, 4), n_fit_components=2, reduced_chi2_value=1.234)
    assert _get_title(spectrum, 5) == "Idx=5 (Idx$_{data}$=0), X=4, Y=3, N$_{comp}$=2, $\\chi_{red}^{2}$=1.234"


@pytest.mark.xfail(
    reason="a spectrum without a position is rejected by the unpacking of the position "
    "before the empty-position guard can handle it, so the title of such a spectrum "
    "raises TypeError",
    strict=True,
)
def test_get_title_without_position():
    """A spectrum without a position gets a title without a location."""
    assert _get_title(SpectrumTuple(), 5) == "Idx=5"


def test_get_path_to_plots():
    """Plots are saved next to the decomposition pickle if given, otherwise
    next to the data pickle."""
    assert _get_path_to_plots("dir_a/data.pickle", None) == Path("dir_a")
    assert _get_path_to_plots("dir_a/data.pickle", "dir_b/results.pickle") == Path("dir_b")


def test_plot_signal_ranges():
    """Each signal interval is marked as a shaded span behind the spectrum."""
    channels = np.arange(N_CHANNELS, dtype=float)
    _, ax = plt.subplots()

    _plot_signal_ranges(ax, SpectrumTuple(signal_intervals=[(10, 20)]), channels, signal_ranges=True)
    assert len(ax.patches) == 1

    _plot_signal_ranges(ax, SpectrumTuple(signal_intervals=[(10, 20)]), channels, signal_ranges=False)
    _plot_signal_ranges(ax, SpectrumTuple(), channels, signal_ranges=True)
    assert len(ax.patches) == 1


def test_plot_individual_components():
    """Each fitted component is drawn as its own curve; with the gaussians
    flag off, no individual components are drawn."""
    channels = np.arange(N_CHANNELS, dtype=float)
    spectrum = SpectrumTuple(
        amplitude_values=[LINE_AMP, 0.3],
        fwhm_values=[LINE_FWHM, 4.0],
        mean_values=[LINE_MEAN, 30.0],
    )

    _, ax = plt.subplots()
    _plot_individual_components(ax, channels, channels, spectrum, gaussians=True)
    assert len(ax.lines) == 2

    _, ax_off = plt.subplots()
    _plot_individual_components(ax_off, channels, channels, spectrum, gaussians=False)
    assert len(ax_off.lines) == 0


def test_data_get_spectrum_training_set(tmp_path):
    """A training-set spectrum carries its data location, noise, signal ranges
    and the truth values of its components."""
    data = _training_set_dict(with_signal_ranges=True)
    data["data_list"][1] = None
    path = tmp_path / "training.pickle"
    dump_pickle(data, path)

    dataset = Data(path_to_data_pickle=path, training_set=True)

    assert dataset.decomposition is None
    assert dataset.header is None
    np.testing.assert_array_equal(dataset.channels, np.arange(N_CHANNELS, dtype=float))
    np.testing.assert_array_equal(dataset.spectral_channels, dataset.channels)
    assert dataset.n_channels == N_CHANNELS

    spectrum = dataset.get_spectrum(0)
    assert spectrum.index == 0
    assert spectrum.position_yx == (0, 0)
    assert spectrum.rms_noise == RMS_NOISE
    assert spectrum.n_fit_components == 1
    assert spectrum.amplitude_values == [LINE_AMP]
    np.testing.assert_array_equal(spectrum.signal_intervals, [[10, 20]])
    assert spectrum.noise_spike_intervals is None


def test_data_get_spectrum_decomposition(tmp_path):
    """A decomposed spectrum carries the fit results of the decomposition; a
    spectrum without index, location and signal-range keys gets None for them."""
    data = _training_set_dict(with_index=False)
    data_path = tmp_path / "data.pickle"
    dump_pickle(data, data_path)
    decomposition_path = tmp_path / "decomposed.pickle"
    dump_pickle(_decomposition_dict(), decomposition_path)

    dataset = Data(path_to_data_pickle=data_path, path_to_decomp_pickle=decomposition_path)

    spectrum = dataset.get_spectrum(0)
    assert spectrum.index is None
    assert spectrum.position_yx == (None, None)
    assert spectrum.signal_intervals is None
    assert spectrum.n_fit_components == 1
    assert spectrum.amplitude_values == [LINE_AMP]
    assert spectrum.fwhm_values == [LINE_FWHM]
    assert spectrum.reduced_chi2_value == 0.9


def test_data_spectral_channels_from_header(tmp_path):
    """With a spectral header the plot axis is the velocity axis derived from
    the header instead of the channel numbers."""
    data = _training_set_dict()
    data["header"] = fits.Header(HEADER)
    path = tmp_path / "data.pickle"
    dump_pickle(data, path)

    dataset = Data(path_to_data_pickle=path)

    assert dataset.header is not None
    # channel i maps to (CRVAL3 + CDELT3 * i) m/s on the synthetic header's
    # spectral axis, converted to km/s
    expected = (HEADER["CRVAL3"] + HEADER["CDELT3"] * np.arange(N_CHANNELS)) * (u.m / u.s).to(u.km / u.s)
    np.testing.assert_allclose(dataset.spectral_channels[:3], expected[:3])
    assert dataset.spectral_channels[-1] == pytest.approx(expected[-1])


def test_figure_layout_properties():
    """The figure layout follows the number of spectra, the column count and
    the channel count."""
    figure = Figure(header=None, n_cols=5, n_channels=100, n_spectra=10, max_rows_per_figure=MAX_ROWS_PER_FIGURE)

    assert figure.n_rows_total == 2
    assert figure.multiple_pdfs is False
    assert figure.colsize == figure.rowsize
    #  wide spectra make the columns wider: colsize = round(rowsize * n_channels / 659, 2)
    assert Figure(header=None, n_channels=800).colsize == pytest.approx(9.41)
    #  a fixed grid layout overrides the row count
    assert Figure(header=None, n_spectra=12, grid_layout=[4, 2]).n_rows_total == 2
    #  more rows than the per-figure maximum are split over multiple files
    assert Figure(header=None, n_cols=5, n_spectra=600, max_rows_per_figure=MAX_ROWS_PER_FIGURE).multiple_pdfs is True


@pytest.mark.xfail(
    reason="the row count is computed with -int(-n_spectra / n_cols), and int truncates "
    "toward zero instead of rounding up, so the last partial row is missed",
    strict=True,
)
def test_figure_n_rows_total_includes_partial_row():
    """A spectrum count that does not fill full rows still needs a row for the
    remaining spectra."""
    assert Figure(header=None, n_cols=5, n_spectra=12).n_rows_total == 3


@pytest.mark.xfail(
    reason="the max_rows_per_figure cached_property shares its name with the dataclass "
    "field, so the field default becomes the raw property object and an explicitly "
    "passed value shadows the property: the capacity is never the intended "
    "minimum of the total row count and the per-figure maximum",
    strict=True,
)
def test_figure_max_rows_per_figure_capacity():
    """The effective per-figure capacity is capped at the total row count."""
    assert Figure(header=None, n_cols=5, n_spectra=12).max_rows_per_figure == 3
    assert Figure(header=None, n_cols=5, n_spectra=600).max_rows_per_figure == 50


def test_figure_fontsize():
    """The fontsize grows with the row size, down to the base size of 10."""
    #  fontsize = 10 +/- int(rowsize - 4): int(7.75 - 4) = 3 -> 13
    assert Figure(header=None, rowsize=7.75).fontsize == 13
    #  int(3.5 - 4) = int(-0.5) = 0 (int truncates toward zero) -> base size 10
    assert Figure(header=None, rowsize=3.5).fontsize == 10


def test_figure_axis_labels():
    """Without a header the axes are labelled by channel and intensity; with a
    spectral header the axis labels come from the header."""
    plain = Figure(header=None)
    assert plain.x_label == "Channels"
    assert plain.y_label == "Intensity"

    labeled = Figure(header=fits.Header(HEADER))
    assert labeled.x_label == f"VRAD [{u.km / u.s}]"
    assert labeled.y_label == "TEMP [K]"

    incomplete = Figure(header=fits.Header({"BTYPE": "TEMP"}))
    assert incomplete.x_label == "Channels"
    #  a missing BUNIT leaves the axis labelled by the brightness type alone
    assert incomplete.y_label == "TEMP"


def test_figure_axes_and_properties():
    """The figure provides a spectrum axis and a residual axis per grid cell;
    both carry the noise-level reference lines and axis labels."""
    figure = Figure(
        header=None, n_cols=2, n_channels=N_CHANNELS, rows_in_figure=1, max_rows_per_figure=MAX_ROWS_PER_FIGURE
    )
    spectral_channels = np.arange(N_CHANNELS, dtype=float)

    plt_figure = figure.prepare_figure()
    ax = figure.get_axis(0)
    assert isinstance(ax, matplotlib.axes.Axes)
    figure.add_figure_properties(ax=ax, rms=RMS_NOISE, spectral_channels=spectral_channels)
    assert ax.get_xlabel() == "Channels"
    assert ax.get_ylabel() == "Intensity"
    #  zero line, plus/minus rms lines and the 3*rms significance line
    assert len(ax.lines) == 4

    residual_ax = figure.get_axis(0, residual=True)
    figure.add_figure_properties(ax=residual_ax, rms=RMS_NOISE, spectral_channels=spectral_channels, residual=True)
    assert residual_ax.get_title() == "Residual"
    #  the significance line is reserved for the spectrum axis
    assert len(residual_ax.lines) == 3

    plt.close(plt_figure)


def test_figure_check_figure_size():
    """A figure that would exceed 2^16 pixels in either direction is rejected."""
    small = Figure(header=None, n_cols=5, n_channels=100, n_spectra=12, max_rows_per_figure=MAX_ROWS_PER_FIGURE)
    small.check_figure_size()

    too_tall = Figure(header=None, n_cols=1, rowsize=20.0, n_spectra=500, max_rows_per_figure=MAX_ROWS_PER_FIGURE)
    with pytest.raises(Exception, match="Image size is too large"):
        too_tall.check_figure_size()

    too_wide = Figure(header=None, n_cols=5, n_channels=100_000, max_rows_per_figure=MAX_ROWS_PER_FIGURE)
    with pytest.raises(Exception, match="Image size is too large"):
        too_wide.check_figure_size()


def test_figure_is_completed():
    """A figure is complete when its row capacity is exhausted or the last
    spectrum is reached."""
    figure = Figure(header=None, n_cols=5, n_spectra=10, max_rows_per_figure=MAX_ROWS_PER_FIGURE)
    assert figure.is_completed(3) is False
    assert figure.is_completed(9) is True

    paged = Figure(header=None, n_cols=5, n_spectra=10, max_rows_per_figure=1)
    assert paged.is_completed(4) is True


def test_plot_spectra_training_set(tmp_path):
    """Spectra of a training set are plotted with their truth-value model,
    individual components, signal ranges and residuals; None entries are
    skipped."""
    path = tmp_path / "training.pickle"
    data = _training_set_dict(n_spectra=4, with_signal_ranges=True)
    data["data_list"][1] = None
    dump_pickle(data, path)
    path_to_plots = tmp_path / "plots"

    plot_spectra(path, path_to_plots=path_to_plots, training_set=True, n_cols=3, dpi=50)

    assert (path_to_plots / "training_plots.pdf").exists()


def test_plot_spectra_multipage(tmp_path):
    """More rows than the per-figure maximum are written as numbered part
    files."""
    path = tmp_path / "training.pickle"
    dump_pickle(_training_set_dict(n_spectra=6), path)
    path_to_plots = tmp_path / "plots"

    plot_spectra(path, path_to_plots=path_to_plots, training_set=True, n_cols=2, max_rows_per_figure=1, dpi=50)

    parts = sorted(path_to_plots.glob("*_plots_part_*.pdf"))
    assert [part.name[-5] for part in parts] == ["1", "2", "3"]


@pytest.mark.xfail(
    reason="with a spectrum count that does not fill full rows, the row count misses the "
    "last partial row, so the axes of the remaining spectra are placed outside the "
    "subplot grid and the plotting raises IndexError",
    strict=True,
)
def test_plot_spectra_partial_last_row(tmp_path):
    """A spectrum count that does not fill full rows is plotted completely."""
    path = tmp_path / "training.pickle"
    dump_pickle(_training_set_dict(n_spectra=7), path)
    path_to_plots = tmp_path / "plots"

    plot_spectra(path, path_to_plots=path_to_plots, training_set=True, n_cols=5, dpi=50)

    assert (path_to_plots / "training_plots.pdf").exists()


def test_plot_spectra_decomposition(tmp_path):
    """Spectra of a decomposition are plotted with their fitted model and
    residuals, and the file is named after the decomposition pickle."""
    data_path = tmp_path / "data.pickle"
    dump_pickle(_training_set_dict(), data_path)
    decomposition_path = tmp_path / "decomposed.pickle"
    dump_pickle(_decomposition_dict(), decomposition_path)
    path_to_plots = tmp_path / "plots"

    plot_spectra(data_path, path_to_plots=path_to_plots, path_to_decomp_pickle=decomposition_path, n_cols=3, dpi=50)

    assert (path_to_plots / "decomposed_plots.pdf").exists()


def test_plot_spectra_default_output_directory(tmp_path):
    """Without an output directory the plots are saved next to the data pickle."""
    path = tmp_path / "training.pickle"
    dump_pickle(_training_set_dict(), path)

    plot_spectra(path, training_set=True, n_cols=3, dpi=50)

    assert (tmp_path / "training_plots.pdf").exists()


def test_plot_spectra_without_fit_results(tmp_path):
    """Spectra without decomposition or training-set data are plotted without
    a model curve and without residuals."""
    path = tmp_path / "data.pickle"
    data = _training_set_dict()
    for key in ["amplitudes", "fwhms", "means", "best_fit_rchi2"]:
        del data[key]
    dump_pickle(data, path)
    path_to_plots = tmp_path / "plots"

    plot_spectra(path, path_to_plots=path_to_plots, n_cols=3, dpi=50)

    assert (path_to_plots / "data_plots.pdf").exists()


def _agd_result(n_components=1, seed=1):
    """Internal result dictionary of an AGD phase, with the fields read by the
    fit-stage plot."""
    rng = np.random.RandomState(seed)
    return {
        "u2": rng.rand(N_CHANNELS),
        "thresh": 0.1,
        "thresh2": 0.2,
        "amps": [LINE_AMP],
        "fwhms": [LINE_FWHM],
        "means": [LINE_MEAN],
        "N_components": n_components,
    }


def _model():
    spectrum = Spectrum(
        intensity_values=_line_spectrum_values(),
        channels=np.arange(N_CHANNELS, dtype=float),
        rms_noise=RMS_NOISE,
    )
    return Model(
        spectrum=spectrum,
        _parameters=[LINE_AMP, LINE_FWHM, LINE_MEAN],
        _n_components=1,
        _amps=[LINE_AMP],
        _fwhms=[LINE_FWHM],
        _means=[LINE_MEAN],
        _modelled_intensity_values=spectrum.intensity_values,
        _rchi2=1.2,
    )


@pytest.mark.parametrize("phase, with_phase2", [("one", False), ("two", True)])
def test_plot_fit_stages(phase, with_phase2):
    """The fit-stage plot renders the phase-one guess, the intermediate fit and,
    in two-phase mode, the phase-two guess and the final fit."""
    model = _model()
    agd_phase1 = _agd_result(seed=1)
    agd_phase2 = _agd_result(seed=2) if with_phase2 else None

    plot_fit_stages(
        model,
        improve_fitting=True,
        perform_final_fit=True,
        ncomps_guess_phase2=1,
        agd_phase1=agd_phase1,
        phase=phase,
        agd_phase2=agd_phase2,
        params_fit_phase1=[LINE_AMP, LINE_FWHM, LINE_MEAN],
    )

    #  one panel each for the phase-one guess, the intermediate fit, the
    #  phase-two guess and the final fit
    assert len(plt.gcf().axes) == 4
