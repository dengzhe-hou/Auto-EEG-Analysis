# Wearable artifact recipe validation

Source: Lee et al., [Scientific Data 13, 595 (2026)](https://doi.org/10.1038/s41597-026-06962-5).
Data: [NEMAR nm001677 version 1.0.0](https://doi.org/10.82901/nemar.nm001677), a CC BY 4.0 conversion of the
[pinned Figshare source release](https://doi.org/10.6084/m9.figshare.30162868.v1).
The 180 EDF recordings and their 360 companion TSV files are not committed
or redistributed. The downloader checks the pinned registry's file size and
checksum for all 540 selected files. No survey or demographic individual-level
data are needed. Use the source-coded participant IDs only for matching.

## Measured result

180 recordings, 30 participants, 7,200 two-second windows (3,600 cue and
3,600 pre-rest). Every within-device ratio was positive. The two fresh
analysis runs produced identical numerical JSON.

| Task | Device | Median log2(cue/rest) | Bootstrap 95% interval |
| --- | --- | ---: | ---: |
| Eye blink | BLP | 1.984 | 1.701–2.159 |
| Eye blink | DSI | 3.549 | 3.250–3.779 |
| Eye blink | MW2 | 2.330 | 1.962–2.549 |
| Jaw clench | BLP | 4.737 | 3.648–5.549 |
| Jaw clench | DSI | 5.477 | 5.017–7.055 |
| Jaw clench | MW2 | 4.577 | 3.929–5.465 |

All six sign tests had Holm-adjusted p = 1.118e-8. Median paired
consumer-minus-DSI differences were negative for both tasks and both
consumer devices (see exact values and intervals in the reference JSON).
The alternating-rest control group medians were within 0.066 log2 units
of zero. The outcome supports the cue/rest feature contrast, not device
ranking or clinical performance.

## Physical units and timing

The source recordings have blank EDF physical-dimension fields. The
matching NEMAR channel TSV specifies microvolts. For the first 20
samples of the selected channel of each of the 180 recordings, the
regression test independently reconstructs physical values from EDF
digital minima/maxima and physical minima/maxima and compares them with
MNE's calibrated microvolt output. The default import without a unit
declaration can interpret the raw physical numbers as volts; ratio-only
tests would not detect this 10^6 amplitude error. The recipe supplies the
unit declaration only if compatible with the file header.
The event regression verifies all 180 sets of 20 task cue samples,
phase boundaries, native sample rates, and complete windows.

## Validation commands

See the parent recipe for the download and run commands. The reference
JSON contains exact observed group quantities, not hard-coded expectations
inside the analysis path. Numerical test tolerances (relative 1e-5 for
feature values; absolute 1e-5 for log-ratios/intervals; 1e-7 µV for
independent EDF calibration) allow small library differences but reject
unit-scale mistakes. Synthetic unit controls verify the known 30 Hz
sine power, gain scaling, malformed events, and participant-level inference.
`AEA_WEARABLE_DATA` enables the real-data test. Without the variable,
that test is explicitly skipped.

The run was executed on Linux CPU, using the versions listed in
[environment.json](environment.json). No model/API calls or GPU were needed.

Development provenance: AI-assisted implementation and testing; research
claims are limited to the computations and public sources documented here.
