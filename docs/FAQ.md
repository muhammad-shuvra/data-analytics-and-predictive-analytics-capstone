# FAQ

## Q: The notebook says it cannot find the files, or the folder listing is empty.
A: The notebooks look in `/content/drive/MyDrive/CIND820_CapstoneProject/`. Check that the folder names are spelled exactly as in Step 2 and that the five text files are in `ProjectData`. If you stored them somewhere else, change the one path line marked in the notebook.

## Q: Colab asks for permission to use Google Drive.
A: Click **Allow** and sign in. Each notebook mounts Drive in its first cell.

## Q: Can I run the notebooks without Google Drive?
A: The notebooks were run in Google Colab with Google Drive, and that is the route to use. Notebook 01 has a settings block at the top that explains how to change the folder path to a local folder.

## Q: Why are the raw files not in this repository?
A: They are large. They are free to download from Statistics Canada (catalogue 72M0003X) under the Statistics Canada Open Licence. The prepared household table, `ProcessedData/household_table.csv`, is stored here.

## Q: My numbers differ very slightly from the report.
A: Results can differ slightly with other library versions. A re-run with scikit-learn 1.9.1 matched every unweighted result exactly, and one weighted random forest cut-off differed by 0.01. Run times also vary by machine and from run to run.

## Q: How long do the notebooks take?
A: Notebook 004 takes about 40 minutes on Colab's standard CPU runtime. Notebook 005 runs in under a minute.
