"""The FFT contains DC. It must not enter the logarithmic filter bank."""
import numpy as np
import pytest

from synthts.bands import band_amplitude, power_complementarity_error


@pytest.mark.parametrize("n", [255, 256, 4096])
def test_fft_mask_preserves_positive_bins_exactly(n):
    grid = np.fft.rfftfreq(n, d=1 / 15)
    positive = grid[1:]
    with np.errstate(divide="raise", invalid="raise"):
        for center in (0.125, 1.0, 2**0.5, 4.0):
            # Original positive-frequency formula, with the default half-octave spacing.
            u = np.abs(np.log2(positive / center))
            reference = np.zeros_like(positive)
            reference[u <= 0.125] = 1.0
            taper = (u > 0.125) & (u < 0.375)
            reference[taper] = np.cos(0.5 * np.pi * (u[taper] - 0.125) / 0.25)
            mask = band_amplitude(grid, center)
            assert mask[0] == 0.0
            np.testing.assert_array_equal(mask[1:], reference)


def test_dc_is_zero_anywhere_in_the_input():
    with np.errstate(divide="raise", invalid="raise"):
        assert band_amplitude(0.0, 1.0) == 0.0
        grid = [[1.0, 0.0], [-0.0, 1.0]]
        np.testing.assert_array_equal(band_amplitude(grid, 1.0), [[1.0, 0.0], [0.0, 1.0]])
        assert band_amplitude([], 1.0).size == 0


def test_power_check_excludes_dc():
    grid = np.fft.rfftfreq(1024, d=1 / 15)
    with np.errstate(divide="raise", invalid="raise"):
        assert power_complementarity_error(grid) == power_complementarity_error(grid[1:])
        assert power_complementarity_error(grid) < 1e-12
        assert power_complementarity_error([0.0, 0.0]) == 0.0
        assert power_complementarity_error([0.0, 1.0]) == 0.0
        assert power_complementarity_error([]) == 0.0
