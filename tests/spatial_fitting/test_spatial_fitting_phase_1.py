"""Unit tests for phase 1 methods of the SpatialFitting class.

The phase 1 refitting loop is covered end-to-end on a synthetic dense field
(helpers.make_refitting_field): a spectrum with a blended fit is replaced by a
spatially coherent single-component fit taken from its neighbors.
"""

import numpy as np
import pytest

from gausspyplus.definitions.spectrum import Spectrum
from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting
from tests.helpers import (
    REFIT_AMP,
    REFIT_FWHM,
    REFIT_MEAN,
    REFIT_N_CHANNELS,
    RTOL_FIT,
    assert_close,
    dump_pickle,
    initialize_stage,
    make_refitting_field,
    make_spatial_fitting_stage,
)

# channels of the synthetic spectra used in the interval tests
CHANNELS = np.arange(REFIT_N_CHANNELS, dtype=float)


def test_define_mask_broad():
    """The broad mask flags spectra whose FWHM exceeds their neighbors by the factor and separation criteria."""
    stage = SpatialFitting()
    stage.length = 16
    stage.shape = (4, 4)
    stage.fwhm_factor = 2.0
    stage.fwhm_separation = 4.0
    stage.broad_neighbor_fraction = 0.5
    stage.decomposition = {
        "fwhms_fit": [
            None,
            [30.5, 40.5, 50.5],
            [10.0],
            [20.0, 40.0],
            [100.0],
            [30.0, 40.0],
            [100.0],
            [30.0, 40.0],
            [100.0, 49.5],
            [30.0, 100.0],
            [100.0],
            [7.0, 2.0],
            [100.0, 50.5],
            [100.0],
            [100.0],
            [6.0, 2.1],
        ]
    }
    mask_broad = stage._define_mask_broad()
    assert np.array_equal(np.flatnonzero(mask_broad), np.array([6, 8, 9, 11]))


def test_settings_from_config_file(tmp_path):
    """Values from a configuration file override the stage defaults."""
    config_file = tmp_path / "config.ini"
    config_file.write_text("[spatial fitting]\nmax_refitting_iteration = 5\n")

    stage = SpatialFitting(config_file=str(config_file))

    assert stage.max_refitting_iteration == 5


def test_check_settings_requires_rchi2_limit_for_rchi2_flagging():
    """Flagging or refitting on reduced chi-square values requires a limit."""
    stage = SpatialFitting()
    stage.path_to_pickle_file = "data.pickle"
    stage.path_to_decomp_file = "decomp.fits.pickle"
    stage.phase_two = False
    stage.refit_rchi2 = True
    stage.flag_rchi2 = True
    stage.rchi2_limit = None

    with pytest.raises(Exception, match="rchi2_limit"):
        stage._check_settings()


def test_phase_1_refits_blended_fit(tmp_path):
    """The full phase 1 run replaces a blended fit with the spatially coherent
    single-component fit of its neighbors and saves the updated results."""
    stage = make_spatial_fitting_stage(tmp_path, size=5, blended_center=True)

    stage.spatial_fitting()

    center = stage.length // 2  # the blended center pixel of the 5x5 field
    assert stage.decomposition["N_components"][center] == 1
    assert_close(stage.decomposition["means_fit"][center], [REFIT_MEAN], rtol=RTOL_FIT)
    assert_close(stage.decomposition["amplitudes_fit"][center], [REFIT_AMP], rtol=RTOL_FIT)
    assert stage.decomposition["refit_iteration"][center] == 1
    assert (tmp_path / "decomp" / "gpy_decomp_sf-p1.pickle").exists()


def test_refit_with_flagged_neighbors(tmp_path):
    """A spectrum whose neighbors are all flagged falls back to their fit
    solutions when 'use_all_neighors' is enabled.

    Every pixel of the field carries the same blended fit, so no unflagged
    neighbor exists for any refit; the recorded neighbor solutions of the
    refitted center pixel are its eight flagged neighbors.
    """
    stage = make_spatial_fitting_stage(tmp_path, size=3, all_blended=True)
    stage.use_all_neighors = True

    stage.spatial_fitting()

    center = stage.length // 2  # the refitted center pixel of the 3x3 field
    assert sorted(stage.neighbor_indices[center]) == [0, 1, 2, 3, 5, 6, 7, 8]


def test_get_refit_interval_blended(tmp_path):
    """The interval of blended components spans them from lower to upper edge."""
    stage = initialize_stage(make_spatial_fitting_stage(tmp_path, size=3))

    interval = stage._get_refit_interval(
        intensity_values=stage.data[4],
        rms=stage.errors[4][0],
        amps=[3.0, 3.0],
        fwhms=[2.0, 2.0],
        means=[14.0, 15.5],
        flag="blended",
    )

    assert interval == [12.0, 17.5]


def test_get_refit_interval_broad(tmp_path):
    """The interval of a broad component spans its FWHM around its mean."""
    stage = initialize_stage(make_spatial_fitting_stage(tmp_path, size=3))

    interval = stage._get_refit_interval(
        intensity_values=stage.data[4],
        rms=stage.errors[4][0],
        amps=[5.0, 3.0],
        fwhms=[8.0, 2.0],
        means=[15.0, 12.0],
        flag="broad",
    )

    assert interval == [7.0, 23.0]


def test_get_refit_interval_residual(tmp_path):
    """A negative dip that is present in the data itself is not a residual
    feature introduced by the fit: no fit component is identified as its cause
    and the interval falls back to the full channel range."""
    from gausspyplus.decomposition.gaussian_functions import multi_component_gaussian_model

    stage = initialize_stage(make_spatial_fitting_stage(tmp_path, size=3))
    # a spectrum containing a negative dip that the fit does not model
    dipped = multi_component_gaussian_model([5.0, -2.5], [4.0, 2.0], [15.0, 8.0], CHANNELS)

    interval = stage._get_refit_interval(
        intensity_values=dipped, rms=0.1, amps=[5.0], fwhms=[4.0], means=[15.0], flag="residual"
    )

    assert interval == [CHANNELS[0], CHANNELS[-1]]


def test_get_refit_interval_residual_confined_to_feature(tmp_path):
    """The interval of a negative residual feature introduced by the fit is
    confined to the channels of the fit component causing the feature."""
    from gausspyplus.decomposition.gaussian_functions import multi_component_gaussian_model

    stage = initialize_stage(make_spatial_fitting_stage(tmp_path, size=3))
    # two real components bridged by a single overly broad fit component:
    # the fit overpredicts the saddle between them, producing a negative
    # residual feature at the saddle channel
    bridged = multi_component_gaussian_model([5.0, 5.0], [2.5, 2.5], [10.0, 20.0], CHANNELS)
    amp, fwhm, mean = 4.0, 12.0, 15.0

    interval = stage._get_refit_interval(
        intensity_values=bridged, rms=0.1, amps=[amp], fwhms=[fwhm], means=[mean], flag="residual"
    )

    # the interval spans the channels of the fit component causing the feature
    assert interval == [max(0.0, mean - fwhm), mean + fwhm]


def test_mask_out_beyond_pixel_range(tmp_path):
    """A pixel range restricts the spectra used by the refitting: all spectra
    beyond the range are masked out and only the in-range spectra have
    neighbors."""
    stage = make_spatial_fitting_stage(tmp_path, size=5)
    stage.pixel_range = {"y": [0, 3], "x": [0, 3]}
    initialize_stage(stage)

    assert np.array_equal(
        np.flatnonzero(stage.nan_mask), np.array([3, 4, 8, 9, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24])
    )

    stage._determine_all_neighbors()
    assert np.array_equal(stage.indices_all, np.array([0, 1, 2, 5, 6, 7, 10, 11, 12]))


def test_determine_spectra_for_flagging_without_ncomps_flags(tmp_path):
    """With the component-count criteria disabled, no spectrum is flagged for
    them and no component-count statistics are computed."""
    stage = initialize_stage(make_spatial_fitting_stage(tmp_path, size=3, blended_center=True))
    stage.flag_ncomps = False
    stage.refit_ncomps = False

    stage.determine_spectra_for_flagging()

    assert not stage.mask_ncomps.any()
    assert stage.ncomps_wmedian is None
    assert stage.ncomps_jumps is None


def test_determine_spectra_for_refitting_all_masked(tmp_path):
    """A field whose spectra are all masked out selects no spectra for
    refitting."""
    _, decomposition = make_refitting_field(size=3)
    decomposition["N_components"] = [None] * 9
    stage = make_spatial_fitting_stage(tmp_path, size=3)
    dump_pickle(decomposition, stage.path_to_decomp_file)
    initialize_stage(stage)

    stage._determine_spectra_for_refitting()

    assert stage.indices_refit.size == 0


def test_initialize_without_header(tmp_path):
    """A prepared pickle without a header initializes the stage from the
    spectra alone: the stage then has no spatial shape or locations."""
    data, _ = make_refitting_field(size=3)
    stage = make_spatial_fitting_stage(tmp_path, size=3)
    del data["header"]
    dump_pickle(data, stage.path_to_pickle_file)
    stage.phase_two = False
    stage._check_settings()

    stage._initialize()

    assert stage.length == 9
    np.testing.assert_array_equal(stage.channels, CHANNELS)
    assert stage.max_fwhm == REFIT_N_CHANNELS // 3
    assert not hasattr(stage, "shape")
    assert not hasattr(stage, "location")


def test_announce_start_writes_log_file(tmp_path):
    """With log output enabled, the stage sets up a logger and creates the
    log directory next to the decomposition results."""
    stage = make_spatial_fitting_stage(tmp_path, size=3)
    stage.log_output = True
    initialize_stage(stage)

    assert stage.logger is not False
    assert (tmp_path / "gpy_log").is_dir()


def test_isolated_spectrum_is_not_flagged_for_component_count(tmp_path):
    """A spectrum whose neighbors are all masked out is not flagged for its
    component count: the weighted median of its neighborhood is its own
    component count, so it cannot differ from it."""
    stage = initialize_stage(make_spatial_fitting_stage(tmp_path, size=3, blended_center=True))
    center = stage.length // 2
    # mask all spectra except the blended center, leaving it without a single
    # valid neighbor
    stage.nan_mask[:] = True
    stage.nan_mask[center] = False

    mask_neighbor, ncomps_wmedian, ncomps_jumps = stage._define_mask_neighbor_ncomps(flag=True)

    ncomps_center = stage.decomposition["N_components"][center]
    assert ncomps_wmedian[center] == ncomps_center
    assert ncomps_jumps[center] == 0
    assert not mask_neighbor[center]


def make_stage_with_rejected_refits(tmp_path):
    """Stage on a noiseless field in which every refit of a neighbor's fit
    solution is rejected.

    The spectra contain no noise, so every refit reproduces the true spectrum
    exactly; the residual of such a fit is zero everywhere and cannot pass the
    normality test, so the new fit solution is always rejected. Only the
    blended flag applies to the center spectrum.
    """
    size = 3
    center = size * size // 2
    data, decomposition = make_refitting_field(size=size, blended_center=True, noise=False)
    decomposition["pvalue"][center] = 0.4
    decomposition["best_fit_rchi2"][center] = 1.0
    decomposition["best_fit_aicc"][center] = 100.0
    stage = make_spatial_fitting_stage(tmp_path, size=size, blended_center=True)
    dump_pickle(data, stage.path_to_pickle_file)
    dump_pickle(decomposition, stage.path_to_decomp_file)
    initialize_stage(stage)
    stage.determine_spectra_for_flagging()
    stage.mask_broad_refit = np.zeros(stage.length, dtype=bool)
    stage.mask_rchi2_refit = stage._define_mask(
        key="best_fit_rchi2", limit=stage.rchi2_limit_refit, flag=stage.refit_rchi2
    )
    stage._define_mask_refit()
    return stage, center


def test_refit_returns_without_fit_results_when_all_refits_are_rejected(tmp_path):
    """A refit whose individual and grouped neighbor solutions are all rejected
    returns without fit results but records that refits were attempted."""
    stage, center = make_stage_with_rejected_refits(tmp_path)

    result = stage.refit_spectrum_phase_1(index=center, i=0)

    assert result[0] == center
    assert result[1] is None
    assert result[3] is True
    assert sorted(result[2]) == [0, 1, 2, 3, 5, 6, 7, 8]


def test_rejected_refit_is_reported_as_unsuccessful(tmp_path):
    """A refit attempt whose new fit solution is rejected is unsuccessful."""
    stage, center = make_stage_with_rejected_refits(tmp_path)
    spectrum = Spectrum(
        intensity_values=stage.data[center],
        channels=stage.channels,
        rms_noise=stage.errors[center][0],
        signal_intervals=stage.signal_intervals[center],
        noise_spike_intervals=stage.noise_spike_intervals[center],
    )

    _, is_successful_refit, was_refit_attempted = stage._try_refit_with_individual_neighbors(
        index=center,
        spectrum=spectrum,
        indices_neighbors=np.array([0, 1, 2, 3, 5, 6, 7, 8]),
        flag="None",
    )

    assert is_successful_refit is False
    assert was_refit_attempted is True


def make_stage_with_exhausted_neighbors(tmp_path):
    """Stage in the second refitting iteration of an all-blended field in
    which every neighbor solution was already used in the previous iteration.

    All spectra are selected for refitting, so no unflagged neighbor exists.
    The previously used neighbor solutions of the center spectrum are skipped
    in the individual refit attempts, leaving the grouped neighbor solution as
    the only remaining refit option.
    """
    stage = initialize_stage(make_spatial_fitting_stage(tmp_path, size=3, all_blended=True))
    center = stage.length // 2
    stage.determine_spectra_for_flagging()
    stage.use_all_neighors = True
    stage.refitting_iteration = 2
    # neighbor solutions of the previous iteration; the reversed order makes
    # them differ from the current neighbor selection
    stage.neighbor_indices[center] = np.array([8, 7, 6, 5, 3, 2, 1, 0])
    stage.mask_refitted = np.zeros(stage.length)
    stage.mask_broad_refit = np.zeros(stage.length, dtype=bool)
    stage.mask_rchi2_refit = stage._define_mask(
        key="best_fit_rchi2", limit=stage.rchi2_limit_refit, flag=stage.refit_rchi2
    )
    stage.indices_refit = np.arange(stage.length)
    stage.locations_refit = np.array(stage.location)[stage.indices_refit]
    return stage


def test_refit_with_grouped_neighbor_solutions(tmp_path):
    """A refit whose individual neighbor solutions were all exhausted falls
    back to the grouped fit solution of all neighbors: the blended pairs of the
    neighboring spectra are averaged into a single component and refit."""
    stage = make_stage_with_exhausted_neighbors(tmp_path)
    center = stage.length // 2

    # the previously used individual neighbor solutions are all skipped, so
    # the individual refit attempts no fit at all
    fit_results, is_successful_refit, was_refit_attempted = stage._try_refit_with_individual_neighbors(
        index=center,
        spectrum=Spectrum(
            intensity_values=stage.data[center],
            channels=stage.channels,
            rms_noise=stage.errors[center][0],
            signal_intervals=stage.signal_intervals[center],
            noise_spike_intervals=stage.noise_spike_intervals[center],
        ),
        indices_neighbors=stage.neighbor_indices[center],
        flag="None",
    )
    assert fit_results is None
    assert is_successful_refit is False
    assert was_refit_attempted is False

    # i is an arbitrary list position of the refit routine, not a spectrum index
    result = stage.refit_spectrum_phase_1(index=center, i=4)

    assert result[0] == center
    assert result[3] is True
    assert result[1]["N_components"] == 1
    assert_close(result[1]["means_fit"], [REFIT_MEAN], rtol=RTOL_FIT)
    assert sorted(result[2]) == [0, 1, 2, 3, 5, 6, 7, 8]


def test_initial_values_from_neighbor_constrain_fwhm(tmp_path):
    """With constrained FWHM values, the initial values of a neighboring fit
    solution limit the FWHM of the refit to the neighbor's value minus and
    plus the FWHM separation."""
    stage = initialize_stage(make_spatial_fitting_stage(tmp_path, size=3))
    stage.constrain_fwhm = True

    fit_components = stage._get_initial_values_from_neighbor(i=0, intensity_values=stage.data[0])

    expected_bounds = [max(0.0, REFIT_FWHM - stage.fwhm_separation), REFIT_FWHM + stage.fwhm_separation]
    assert fit_components["1"]["fwhm_bounds"] == expected_bounds


def test_spatial_fitting_only_prints_flags(tmp_path):
    """With flag printing enabled, the stage reports the flagged spectra and
    returns without refitting or saving results."""
    stage = make_spatial_fitting_stage(tmp_path, size=3, blended_center=True)
    stage.only_print_flags = True

    stage.spatial_fitting()

    assert stage.decomposition["N_components"][4] == 2
    assert not (tmp_path / "decomp" / "gpy_decomp_sf-p1.pickle").exists()
