# Machine Learning Model Assessing the Temporal Stability of Food Insecurity Predictors

**Author:** Muhammad Mizanur Shuvra  
**Course:** CIND820 Capstone, Toronto Metropolitan University  
**Supervisor:** Professor Ceni Babaoglu, PhD  
**Current stage:** Milestone 4, final results and report (all three research questions answered)

## Project overview

This project examines whether models developed using earlier Canadian survey data remain useful for predicting household food insecurity in later periods, and whether incorporating newer data improves later predictive performance.

The analysis uses Canadian Income Survey (CIS) Public Use Microdata Files for the 2018–2022 reference years.

## Research questions

1. Which household characteristics are associated with food insecurity across Canadian survey periods from 2018 to 2022?
2. How well do prediction models trained on pre-pandemic data generalize to subsequent survey periods?
3. Does incorporating more recent data improve the out-of-time predictive performance of different modelling approaches?

## Where the project stands

| Milestone | What it covers | Files |
|---|---|---|
| 1. Project design | Question, data and approach | report |
| 2. Architecture and data audit | Reading the raw files, building the household dataset, exploring the data | notebooks 00, 01, 02 |
| 3. Initial results and code | Logistic regression baseline for RQ2: fitted on 2018, checked on 2019, refitted on 2018–2019 and tested on 2020, 2021 and 2022 | notebook 003, `code/m3_helpers.py` |
| 4. Final results | RQ2 and RQ3 for logistic regression, decision tree and random forest, with a stability check; RQ1 odds ratios by year | notebooks 004 and 005, `code/m4_helpers.py` |

## Quick start: how to reproduce the analysis

1. Download the CIS files and dictionaries as described in `data/README.md` (only needed to rebuild the household table).
2. Run notebooks **00, 01 and 02** in that order. Notebook 01 builds `ProcessedData/household_table.csv`. The finished table is also stored in this repository, so you can skip steps 1 and 2 and start at notebook 003.
3. Run notebooks **003, 004 and 005** in that order. Notebooks 004 and 005 need only `household_table.csv` and the helper files in `code/`.
4. Inside each notebook, run the cells from top to bottom in the order shown in the tables below. Do not skip a cell.

## Data source and access

The source data and accompanying dictionaries are published by Statistics Canada:

- [Canadian Income Survey public-use microdata, Catalogue 72M0003X](https://www150.statcan.gc.ca/n1/en/catalogue/72M0003X)
- [Persistent product DOI](https://doi.org/10.25318/72m0003x-eng)

Download the 2018–2022 files and the corresponding data dictionaries. If a link is temporarily unavailable, search the Statistics Canada website for catalogue number **72M0003X**. The source files are fixed-width text; their layouts must be read using the dictionary for the corresponding year. The raw files are not stored here (too large).

The prepared dataset, `ProcessedData/household_table.csv` (one row per household, 201,171 rows and 21 columns), is stored in this repository and can also be rebuilt with notebook 01.

## Analytical sample and outcome

The prepared dataset contains **201,171 household observations** across five survey cycles. One household record is selected using the major-income-earner indicator. The analysis retains single-person households and households containing one economic family.

The binary outcome (`food_insecure`, created from the survey variable `FSCHHLDM`) distinguishes food-secure households from households reporting marginal, moderate or severe food insecurity. Households are not linked across years.

## Notebook 004: order of the cells (RQ2 and RQ3)

Run the cells from top to bottom. The order matters because each step uses what the earlier steps fixed. Nothing is chosen on the test years (2020–2022).

| Cell | What it does | Years used | Needs |
|---|---|---|---|
| 1 | Set-up: mounts Drive, loads the household table, prints software versions | – | – |
| 2 | Fixes the predictors, the year splits and the three models | – | Cell 1 |
| 2b | Chooses the decision tree and random forest settings by 5-fold cross-validation | 2018 only | Cell 2 |
| 3 | Fits each model on 2018, chooses its cut-off on 2019 (F1 rule), freezes it and saves it to `frozen_thresholds_m4.txt` before any test year is scored | 2018, 2019 | Cells 2, 2b |
| 3b | Stability check: 15 folds (5 × 3) with the Friedman test, Wilcoxon tests and Holm adjustment | 2018–2019 | Cell 3 |
| 3c | Trade-off table: each model at the 0.50 cut-off, the F1 cut-off and Youden's J | 2019 | Cell 3 |
| 3d | Figure 7: confusion matrices for logistic regression on 2019 (draws from the file saved by Cell 3c) | 2019 | Cells 1, 3c |
| 4 | RQ2: refits on 2018–2019 and scores 2020, 2021 and 2022 once, with the frozen cut-offs | 2018–2022 | Cell 3 |
| 5 | RQ2 summary: level in each year and the change from 2020 to 2022 | 2020–2022 | Cell 4 |
| 6 | RQ3: fixed model against models updated with 2020 (scored on 2021) and 2020–2021 (scored on 2022), same frozen cut-offs | 2018–2022 | Cells 3, 4 |
| 6b | RQ3 check: average predicted probability against the actual share of food-insecure households | 2018–2022 | Cell 6 |
| 7 | Figure 11: ROC-AUC by model, test years and the 15 folds (draws from files saved by Cells 3b and 4) | – | Cells 1, 3b, 4 |

Cells 1 to 3c use only 2018 and 2019. Cells 4, 5, 6 and 6b use the test years and were run once, after the models, settings and cut-off rule were fixed. The main RQ2 and RQ3 results are unweighted; weighted results are a sensitivity check.

Approximate run time on Colab's standard CPU runtime: about 40 minutes for the whole notebook. The slowest cells are Cell 6 (about 13 minutes), Cell 3b (about 10 minutes), Cell 6b (about 6 minutes) and Cell 2b (about 4 minutes). **Run times vary by machine and from run to run; the times in the report (Table 5) are from one run on 25 November 2026.**

## Notebook 005: order of the cells (RQ1)

Run cells 1 and 2 first, in order, then cells 3 to 6 in order. Cell 3 fits one weighted logistic regression per year (statsmodels, binomial family, no penalty); Cell 4 puts the odds ratios side by side with 95% confidence intervals; Cell 5 checks the overlap between household size and presence of children; Cell 6 draws the figure of odds ratios by year. The notebook runs in under a minute.

## Where each report figure and table comes from

| Report item | Source |
|---|---|
| Figures 1, 3, 9 | Notebook 02, saved in `EDA_outputs/` |
| Figures 2, 6 | Notebook 003 (Step 5 and Step 7b) |
| Overview pipeline diagram (opening page), Figure 4 (pipeline), Figure 5 (stability check) | `figures/` (diagrams) |
| Figure 7 | Notebook 004, Cell 3d (counts from Cell 3c) |
| Figure 8 | Notebook 004, Cell 4 |
| Figure 10 | Notebook 005, Cell 6 |
| Figure 11 | Notebook 004, Cell 7 |
| Table 4 (test years) | Notebook 004, Cells 4 and 5 |
| Table 5 (time cost) | Notebook 004, Cells 3, 3b and 4 |
| Table 9 (fixed and updated models) | Notebook 004, Cell 6 |

## Folder structure

```
README.md
requirements.txt
notebooks/         00_data_check.ipynb
                   01_build_household_dataset.ipynb
                   02_eda.ipynb
                   003_initial_results_logistic_regression_simple.ipynb
                   004_rq2_rq3_model_comparison.ipynb
                   005_rq1_odds_ratios_by_year.ipynb
compiled/          HTML copies of the notebooks (and a PDF of notebook 003)
code/              m3_helpers.py, m4_helpers.py
data/              README.md (where to get the source files)
ProcessedData/     household_table.csv and three small tables made by notebook 01
EDA_outputs/       tables and figures from notebook 02
M4_outputs/        tables and figures from notebooks 004 and 005
figures/           the overview pipeline diagram, the Figure 4 pipeline diagram and the stability-check diagram
docs/              setup guides: 1_get_the_data.md, 2_open_in_colab.md, 3_check_variable_counts.md, FAQ.md
```

`M4_outputs/` holds, among others: `frozen_thresholds_m4.txt` (the cut-offs, written with a time stamp before any test year was scored), `settings_search_2018.csv`, `m4_validation_2019.csv`, `m4_fold_stability.csv`, `m4_tradeoff_2019.csv`, `rq2_test_2020_2022.csv`, `rq3_fixed_vs_updated.csv`, `rq3_mean_probability_check.csv`, the `rq1_*` tables, and the figures.

## Running the notebooks in Google Colab

The notebooks read and write files in Google Drive, in a folder called `CIND820_CapstoneProject`:

```
CIND820_CapstoneProject/
  ProjectData/      the five CIS PUMF text files (CIS2018_PUMF.txt ... CIS2022_PUMF.txt)
  ProcessedData/    household_table.csv (made by notebook 01)
  EDA_outputs/      made by notebook 02
  code/             m3_helpers.py, m4_helpers.py
  M3_outputs/       made by notebook 003
  M4_outputs/       made by notebooks 004 and 005
```

1. Copy `m3_helpers.py` and `m4_helpers.py` from this repository's `code/` folder into `code/` in Drive.
2. Copy `household_table.csv` from this repository's `ProcessedData/` folder into `ProcessedData/` in Drive (or build it with notebooks 00 to 02).
3. Open each notebook in Google Colab. Each notebook mounts Google Drive first; click Allow when asked.
4. Keep the original source files unchanged so that preparation steps remain traceable.

A fixed random seed (820) makes the decision tree and random forest results repeatable.

## Software

Google Colab, Python 3.13.18, with pandas 2.2.3, scikit-learn 1.6.1, statsmodels 0.15.0, scipy 1.16.3, numpy and matplotlib. Each notebook prints its versions in its first cell. `requirements.txt` lists the packages.

Results can differ very slightly with other library versions: a re-run with scikit-learn 1.9.1 matched every unweighted result exactly, and one weighted random forest cut-off differed by 0.01.

## Interpretation

Weighted results use FWEIGHT from the selected major-income-earner record as a working household weight, so they are sensitivity results rather than official household estimates, and the RQ1 confidence intervals are approximate (no survey bootstrap weights are in the public files).

The annual files are repeated cross-sectional surveys. Associations do not establish causation.

## Attribution and AI assistance

Source data: Statistics Canada, Canadian Income Survey. Data use follows the [Statistics Canada Open Licence](https://www.statcan.gc.ca/en/terms-conditions/open-licence).

AI use in this repository: Claude (Anthropic) drafted the code in notebooks 003, 004 and 005 and in the helper files `m3_helpers.py` and `m4_helpers.py`, helped with troubleshooting, drew the figures and diagrams, and drafted the setup guides in `docs/`. ChatGPT drafted an early version of the notebook 003 code. The author ran every notebook in Google Colab, checked the outputs against the saved tables, wrote the notes under each notebook cell, with ChatGPT helping to edit them, made all analysis decisions, and is responsible for all material in this repository.
