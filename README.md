# SynthTS v2.0.2

**English** · [简体中文](README.zh-CN.md) · [Installation](INSTALL.md) · [Examples](examples/README.md)

SynthTS generates **Phoenix-format magnetotelluric (MT) and audio-magnetotelluric (AMT) time series** from XMLSITE forward models. Use the supplied stations to test an acquisition-file reader, check an impedance estimator against a known model, or generate two stations driven by the same source.

The synthesis engine runs locally with Python and NumPy. Both MT and AMT calibration templates are included. The package name is `smtts`, while the command and Python module are `synthts`.

## First run

Clone the repository and open a terminal in its root. Use **Python 3.10 or newer** in a fresh virtual environment. The [installation guide](INSTALL.md) includes the exact Windows, macOS and Linux commands, as well as a runtime-only installation.

```sh
python -m pip install ".[dev]"
python -m synthts -selftest
```

Look for **`SELFTEST PASS`**. The check synthesizes a known model with both engines and estimates apparent resistivity at 1 Hz. The last line starts with `SYNTHTS_SUMMARY ` followed by JSON. For this check, `passed` should be `true`.

## Generate your first records

Run these examples from the repository root. Use a new output directory for each run. The durations are in seconds of simulated time.

### MT · continuous noise

```sh
python -m synthts -model examples/mta.XMLSITE -mode MT -source noise -dur 1800 -seed 42 -out runs/mt
```

### AMT · line spectrum

```sh
python -m synthts -model examples/mtb.XMLSITE -mode AMT -source lines -dur 120 -seed 42 -out runs/amt
```

| Run | Station table | Time series | Interpolated model |
| --- | --- | --- | --- |
| `runs/mt` | `MTA.TBL` | `MTA.TS3`, `MTA.TS4`, `MTA.TS5` | `MTA_dense.XMLSITE` |
| `runs/amt` | `MTB.TBL` | `MTB.TS2`, `MTB.TS3`, `MTB.TS4` | `MTB_dense.XMLSITE` |

Each example produces five files. The short records are suitable for validating installation and file handling. For low-frequency estimates, increase `-dur` and check the number of usable windows. See the [two-station example and quality check](examples/README.md) for the next step.

## Choose a source

| Option | Use | Calibration reported in the summary |
| --- | --- | --- |
| `-source noise` (default) | Continuous spectra with time-varying energy | `acquisition_sample_rate` |
| `-source lines` | Controlled tests on a discrete frequency grid | `legacy_anchor_frequency` |

The mode (`MT` or `AMT`) selects the acquisition bands. The source controls how the excitation is synthesized. Noise calibration follows the sample rate of each recorded band. Check `calibration_routing` when comparing older experiments. An EDI replay uses measured responses, so it cannot independently validate an estimator on the same measurements.

**v2.0.2** · Cleaned documentation and CLI examples. Default templates now use a synthetic station name. Waveforms and calibration data are unchanged.

**v2.0.1** · The filter bank assigns zero weight to the DC bin without taking its logarithm. The positive-frequency response is unchanged. To check both engines with numerical warnings treated as errors, run `python -W error::RuntimeWarning -m synthts -selftest`.

## Run the tests

```sh
python -m pytest -q
```

The tests cover both acquisition modes, deterministic replay, error handling, response formats, quality checks and the documented commands. Run `python -m synthts -info` for band details or `python -m synthts -h` for all options. Some diagnostic messages are in Chinese. The JSON field names are stable across the two examples.

For a reproducible report include the commit from `git rev-parse HEAD`, Python and NumPy versions, the command and its final summary. The summary contains file paths. Redact local paths and use the included synthetic models in public bug reports.

## Citation and license

Wang P., Chen X. and Zhang Y. (2023). [Synthesizing magnetotelluric time series based on forward modeling](https://doi.org/10.3389/feart.2023.1086749). *Frontiers in Earth Science*, 11, 1086749.

[Software citation](CITATION.cff) · [GNU GPL v3](LICENSE)
