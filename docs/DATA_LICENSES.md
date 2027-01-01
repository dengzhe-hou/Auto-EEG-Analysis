# Data attribution and licenses

AEA software components authored solely by Dengzhe Hou are released under the [MIT + NO CLAUDE License (MITNC-1.0)](../LICENSE-HOU). The [MIT license](../LICENSE) applies to other contributors’ code and prior releases. Neither license covers the data files listed here, which are derived from ERP CORE.

## ERP CORE

ERP CORE was created by Emily S. Kappenman, Jaclyn L. Farrens, Wendy Zhang, Andrew X. Stewart and Steven J. Luck.

- **Article:** Kappenman, E. S., Farrens, J. L., Zhang, W., Stewart, A. X., & Luck, S. J. (2021). ERP CORE: An open resource for human event-related potential research. *NeuroImage*, 225, 117465. <https://doi.org/10.1016/j.neuroimage.2020.117465>
- **Data:** <https://doi.org/10.18115/D5JW4R>
- **Project site:** <https://erpinfo.org/erp-core>

**License.** We share the files below under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), the license given on the project site and in the [license file of the BIDS raw data](https://osf.io/download/2ybeq/). One [dataset description file](https://osf.io/download/scqw7/) says CC BY 4.0, so we follow the stricter of the two. If you share these files or adapted versions of them, credit the ERP CORE authors, keep the license notice, state your changes and use the same license.

**Changes made by AEA.** The recordings were preprocessed, epoched and averaged by condition. The files hold the resulting participant waveforms, amplitudes, comparison errors, group statistics or figures. They do not contain the continuous EEG recordings. The ERP CORE authors have not endorsed this work.

| Files | Content |
|---|---|
| `docs/assets/n400-example.png` | N400 example figure |
| `docs/assets/home/trace-*.svg`, `overview-*.svg`, `social-card.*`, `icon.svg` | Homepage and README drawings of the N400 example waveforms |
| `docs/assets/home/paper-fig3*.png` | Panels b–d of Fig. 3 in [arXiv:2612.50781](https://arxiv.org/abs/2612.50781), N400 group results |
| `tools/examples/n400/recipe_case_figure_data.npz`, `recipe_case_results.json` | N400 example waveforms and results |
| `templates/backends/validation/ft_p3_minus6db.json`, `ft_p3_passband.json` | P3 results from the FieldTrip template |
| `tools/tests/fixtures/certification/benchmark/*.json` | Amplitude and waveform comparisons between toolboxes |
| `tools/tests/fixtures/certification/benchmark/cluster_cert/**/*.mat` | N170 difference waves and cluster statistics |
| `tools/tests/fixtures/certification/validation/*.json` | ERN, MMN, N170, N400 and P3 group results |

The same terms apply to copies of these files in earlier releases and in the Python package.
