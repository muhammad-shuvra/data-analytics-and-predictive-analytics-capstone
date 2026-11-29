# Step 2: Put the files in Google Drive and open the notebooks in Colab

## Goal
Set up the folders that the notebooks expect and run the notebooks in Google Colab.

## Do this
1. In Google Drive, under My Drive, create a folder called `CIND820_CapstoneProject`. Inside it, create these folders: `ProjectData`, `ProcessedData`, `EDA_outputs`, `code`, `M3_outputs`, `M4_outputs`.
2. Put the five CIS text files from Step 1 in `ProjectData`.
3. Copy `m3_helpers.py` and `m4_helpers.py` from this repository's `code/` folder into `code/` in Drive.
4. Copy `household_table.csv` from this repository's `ProcessedData/` folder into `ProcessedData/` in Drive. (Notebooks 004 and 005 need only this file and the two helper files. You can also build the table yourself by running notebooks 00, 01 and 02.)
5. Go to https://colab.research.google.com, choose **File > Upload notebook**, and select a notebook from this repository's `notebooks/` folder.
6. Run the first cell. Click **Allow** when Colab asks to connect to your Google Drive.
7. Run the notebooks in this order: 00, 01, 02, 003, 004, 005. Inside each notebook, run the cells from top to bottom. The main README has a table with the cell order for notebooks 004 and 005.

## You should see
In notebook 00, Step 2 prints five file paths, one for each year.

## If not
See [FAQ](FAQ.md).
