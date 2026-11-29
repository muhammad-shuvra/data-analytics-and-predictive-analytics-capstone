# notebooks/

Run in order. Inside each notebook, run the cells from top to bottom (the main README has a table of the cell order for notebooks 004 and 005).

1. 00_data_check.ipynb (checks the raw files)
2. 01_build_household_dataset.ipynb (builds ProcessedData/household_table.csv)
3. 02_eda.ipynb (exploratory analysis; saves to EDA_outputs/)
4. 003_initial_results_logistic_regression_simple.ipynb (Milestone 3: baseline logistic regression, uses code/m3_helpers.py)
5. 004_rq2_rq3_model_comparison.ipynb (Milestone 4: RQ2 and RQ3 with logistic regression, decision tree and random forest; uses code/m3_helpers.py and code/m4_helpers.py; saves to M4_outputs/)
6. 005_rq1_odds_ratios_by_year.ipynb (Milestone 4: RQ1 odds ratios by year; in this notebook, run cells 1 and 2 first, in order)

Notebooks 004 and 005 need only household_table.csv and the two helper files.
