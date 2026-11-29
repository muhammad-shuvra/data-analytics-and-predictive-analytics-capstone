# Step 3: Check the files against the expected counts (notebook 00)

## Goal
Confirm that the five files open correctly, that each year has the number of person rows and households reported in the project, and that the later files contain more variables than the earlier ones.

## Do this
1. Open `00_data_check.ipynb` in Colab and run the cells from top to bottom.
2. Compare the output with the numbers below.

## You should see
Length of the first record in each file (the later files are longer because they contain more variables), with no commas in any file:

| Year | 2018 | 2019 | 2020 | 2021 | 2022 |
|---|---|---|---|---|---|
| Characters in the first row | 1,188 | 1,188 | 1,189 | 1,854 | 1,890 |

At the end of the notebook:

| Year | Person rows | Households | Same food security status within household | One major income earner per household |
|---|---|---|---|---|
| 2018 | 94,336 | 40,857 | True | True |
| 2019 | 72,643 | 31,658 | True | True |
| 2020 | 123,718 | 53,882 | True | True |
| 2021 | 89,939 | 39,243 | True | True |
| 2022 | 96,302 | 41,978 | True | True |

## If not
See [FAQ](FAQ.md).
