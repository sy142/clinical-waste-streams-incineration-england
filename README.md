# Clinical waste streams and incineration in acute hospital trusts in England, 2018/19–2025/26: A longitudinal study

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25606578.svg)](https://doi.org/10.5281/zenodo.25606578)

This repository contains the analysis code, the input data and the tables and figures of a study of all 133 acute hospital trusts in England. The study follows the weight of clinical waste sent to high temperature incineration, to alternative treatment and to the offensive waste stream through eight annual returns of the Estates Returns Information Collection, and it tests whether the yearly trends in incineration and alternative treatment changed by the same proportion after 2022/23, the year in which the national 20:20:60 target was set.

The analysis comprises:

- a panel of 133 trusts in which merged trusts are followed together with their predecessors, with the published amendments applied to the returns
- Poisson regression of yearly weight with an effect for each trust and stream and a change of slope after 2022/23, with standard errors clustered by trust
- the change in incinerated tonnes of trusts that met the target and of trusts above the 20% line, each relative to the other trusts
- thirteen comparisons with P values adjusted by the Holm method
- sensitivity analyses in which returns out of line are replaced, years and trusts are left out, clinical waste sent to municipal plants is added, each trust has an effect in each year, trusts are resampled, the break is placed before the strategy, and expenditure and NHS providers outside the sample are examined
- modelled emissions with two sets of emission factors, expenditure at constant prices, and incineration in relation to admissions, outpatient attendances and occupied bed days

## Tables and figures of the article

| Item | Files |
|---|---|
| Tables 1 and 2 | `tables/Table_1.csv`, `tables/Table_2.csv` |
| Figures 1 and 2 | `figures/Figure_1.pdf`, `figures/Figure_2.pdf`, and the same figures as LZW-compressed TIFF at 600 dpi |
| Tables A.1 to A.9 and A.11 to A.14 | `tables/Table_A1.csv` to `tables/Table_A14.csv`, with their titles and notes in `tables/Appendix_A.csv` |
| Every estimate in machine-readable form | `tables/Estimates.csv` |

## Data

All inputs are public and are included in `data/` as they were downloaded. `data/sources.csv` gives the address, the size and the SHA-256 checksum of each file, and the script stops if a file differs from its checksum.

- **Estates Returns Information Collection (NHS England).** Site-level returns for 2018/19 to 2025/26 (`eric_site_*.csv`), the amendment files published with the returns (`eric_amendments_*.xlsx`) and the data definitions of 2022/23 and 2025/26. The amendment of 2018/19 was transcribed from the data quality report of that year (`eric_amendments_2018-19.csv`).
- **Hospital Episode Statistics (NHS England).** Admitted patient care and outpatient activity by provider for 2022–23 and 2025–26.
- **Bed Availability and Occupancy, overnight (NHS England).** Quarterly files for 2022–23 and 2025–26.
- **Organisation Data Service (NHS England).** Succession records of trusts that merged (`successors.csv`).
- **GDP deflators at market prices (HM Treasury).** October 2026.
- **Statements from trust documents.** `documents.csv` holds one statement for each of five trusts, as printed in Table A.9, with the reference numbers of the article.
- **Checks.** `checks.csv` lists 138 values quoted in the article. The script recalculates each of them and stops if one differs.

The files of NHS England and HM Treasury contain public sector information licensed under the Open Government Licence v3.0.

## Repository structure

- `analysis.py` is the single script. It reads `data/`, builds the panel, fits every model and writes `tables/` and `figures/`.
- `requirements.txt` lists the package versions.
- `data/` holds the inputs described above, and `data/fonts/` the typeface of the figures (Fira Sans, with its licence in `OFL.txt`).
- `tables/` and `figures/` hold the output of the script.

## How to run

The commands are run from the repository root, with Python 3.13.

```
python -m pip install -r requirements.txt
python analysis.py
```

A run takes about half a minute and ends with the line `138 of 138 listed values agree with the text.` The tables are reproduced exactly, `Estimates.csv` apart from line endings on systems other than Windows. The figures in this repository were drawn on Windows, and on other operating systems a small share of their pixels differs because typefaces are rendered differently.

## License

The code is released under the MIT License (`LICENSE`). The tables and figures are released under the Creative Commons Attribution 4.0 International License (CC BY 4.0). The input files of NHS England and HM Treasury remain under the Open Government Licence v3.0, and the font files in `data/fonts/` are distributed under the SIL Open Font License 1.1.
