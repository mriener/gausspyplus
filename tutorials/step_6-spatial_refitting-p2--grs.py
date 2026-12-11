import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from gausspyplus.processing.finalize import Finalize
from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting
from gausspyplus.plotting.plotting import plot_spectra


def main():
    #  Initialize the 'SpatialFitting' class and read in the parameter settings from 'gausspy+.ini'.
    spatial_fitting = SpatialFitting(config_file="gausspy+.ini")

    #  The following lines will override the corresponding parameter settings defined in 'gausspy+.ini'.

    #  filepath to the pickled dictionary of the prepared data
    spatial_fitting.path_to_pickle_file = Path("decomposition_grs", "gpy_prepared", "grs-test_field.pickle")
    #  Filepath to the pickled dictionary of the decomposition results
    spatial_fitting.path_to_decomp_file = Path(
        "decomposition_grs", "gpy_decomposed", "grs-test_field_g+_fit_fin_sf-p1.pickle"
    )
    #  Try to refit blended fit components
    spatial_fitting.refit_blended = True
    #  Try to refit spectra with negative residual features
    spatial_fitting.refit_neg_res_peak = True
    #  Try to refit broad fit components
    spatial_fitting.refit_broad = True
    #  Flag spectra with non-Gaussian distributed residuals
    spatial_fitting.flag_residual = True
    #  Do not try to refit spectra with non-Gaussian distributed residuals
    spatial_fitting.refit_residual = False
    #  Try to refit spectra for which the number of fit components is incompatible with its direct neighbors
    spatial_fitting.refit_ncomps = True
    #  We set the maximum allowed difference in the number of fitted components compared to the weighted median of all immediate neighbors to 1
    spatial_fitting.max_diff_comps = 1
    #  We set the maximum allowed difference in the number of fitted components between individual neighboring spectra to 2
    spatial_fitting.max_jump_comps = 2
    #  We will flag and try to refit all spectra which show jumps in the number of components of more than 2 to at least two direct neighbors
    spatial_fitting.n_max_jump_comps = 1
    #  Maximum difference in offset positions of fit components for grouping. We use double the value than in phase 1.
    spatial_fitting.mean_separation = 4.0
    #  Maximum difference in FWHM values of fit components for grouping.
    spatial_fitting.fwhm_separation = 4.0
    #  Minimum required weight for neighboring features; for the default settings this would require that either the two immediate horizontal or vertical neighbors show a common feature or one of the immediate horizontal or vertical neighbors in addition to the two outermost neighbors in the same direction
    spatial_fitting.min_weight = 0.6

    #  Start phase 2 of the spatially coherent refitting
    spatial_fitting.spatial_fitting(continuity=True)

    #  (Optional) Plot maps of the reduced chi-square values and the number of fitted components

    #  Initialize the 'Finalize' class and read in the parameter settings from 'gausspy+.ini'.
    finalize = Finalize(config_file="gausspy+.ini")
    #  Filepath to pickled dictionary of the prepared data.
    finalize.path_to_pickle_file = spatial_fitting.path_to_pickle_file
    #  Filepath to the pickled dictionary with the decomposition results
    path_to_decomp_pickle = Path("decomposition_grs", "gpy_decomposed", "grs-test_field_g+_fit_fin_sf-p2.pickle")
    #  Load the decomposition results
    finalize.path_to_decomp_file = path_to_decomp_pickle
    #  Produce a FITS image showing the number of fitted components
    finalize.produce_component_map()
    #  Produce a FITS image showing the reduced chi-square values
    finalize.produce_rchi2_map()

    #  (Optional) Plot some of the spectra and the decomposition results

    #  Filepath to pickled dictionary of the prepared data.
    path_to_pickled_file = spatial_fitting.path_to_pickle_file
    #  Directory in which the plots are saved.
    path_to_plots = Path("decomposition_grs", "gpy_plots")
    #  Here we select a subregion of the data cube, whose spectra we want to plot.
    pixel_range = {"x": [30, 34], "y": [25, 29]}
    plot_spectra(
        path_to_pickled_file,
        path_to_plots=path_to_plots,
        path_to_decomp_pickle=path_to_decomp_pickle,
        signal_ranges=True,
        pixel_range=pixel_range,
    )


if __name__ == "__main__":
    main()
