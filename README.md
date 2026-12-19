# Industrial Machine Failure Prediction

This project uses the supplied AI4I 2020 dataset to train and compare Logistic Regression, Decision Tree, and Random Forest classifiers. The dashboard covers all 11 project points and provides a form for new readings.

## Run on Windows (PowerShell)

1. Open PowerShell in this project folder.
2. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that PowerShell window, then activate again.

3. Install packages:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Train the models and save the report:

   ```powershell
   python train_model.py
   ```

5. Start the dashboard:

   ```powershell
   streamlit run app.py
   ```

The browser opens the dashboard. Use **Try a machine** to enter a new record.

## Data and modeling notes

- `data/ai4i2020.csv` is the CSV from the provided ZIP.
- Inputs are `Type` plus the five numeric operating measurements.
- `UDI`, `Product ID`, and the failure-mode indicators (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are excluded from inputs. The latter are closely tied to the target and could leak failure information.
- A stratified 80/20 split is used. Five-fold cross-validation and GridSearchCV use failure-class recall. The tuned model with the highest mean cross-validation recall is selected; its test set is evaluated separately.
- This is a classroom demonstration model, not a safety control for operating machinery.

The generated model and measured results are saved in `artifacts/`.

## Section C checklist

| # | Requirement and sub-points | Status | Where it appears |
|---|---|---|---|
| 1 | Load CSV; inspect rows, columns, types, and target | Done | Menu: Start here |
| 2 | Missing values, duplicates, class balance, statistics, charts, and feature relationship | Done | Menu: Explore the data |
| 3 | Choose X/y; remove IDs and leakage flags; encode Type; scale numeric values | Done | Menu: Clean the inputs; `train_model.py` pipeline |
| 4 | Stratified 80/20 training and test split | Done | Menu: Train and test split; `train_model.py` |
| 5 | Train Logistic Regression, Decision Tree, and Random Forest | Done | Menu: Three models; `artifacts/results.json` |
| 6 | Accuracy, precision, recall, F1, and confusion matrix per model | Done | Menu: Compare models |
| 7 | Five cross-validation scores and average for each model | Done | Menu: Five-fold check |
| 8 | GridSearchCV, best settings, and best recall score per model | Done | Menu: Tune the models |
| 9 | Choose by tuned cross-validation recall; test the selected model | Done | Menu: Best model |
| 10 | Collect Type and five readings; predict label and probability | Done | Menu: Try a machine |
| 11 | Save preprocessing and model; provide a runnable prediction interface | Done | `artifacts/machine_failure_model.joblib`; menu: Save and run; this README |
