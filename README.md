# Predicting home CO₂ emissions in England from EPC data

LDS7003M group project. A regression analysis of 2025 Energy Performance Certificates, plus a small web app built on the final model: you describe a home, and it shows the predicted CO₂ per year and how much each retrofit upgrade would save.

It uses the Gradient Boosting model trained in `LDS7003M_EPC_CO2_Regression.ipynb` on 2025 EPC certificates for England (test R² 0.91, MAE 0.33 t/yr).

**Live app:** [https://epc-co2-app.streamlit.app/]

The app is hosted on Streamlit Community Cloud. If nobody has used it for a while it goes to sleep, so you may need to click the button to wake it up (takes about 30 seconds).

---

## What's in this repository

```
epc-co2-app/
├── LDS7003M_EPC_CO2_Regression.ipynb   ← the full analysis
├── app.py                               ← the demo app
├── epc_model.joblib                     ← trained model, saved by the notebook
├── requirements.txt                     ← packages for the app
└── README.md
```

The EPC data itself is not included (about 7.8 GB). See below for how to get it.

---

## Running the analysis (notebook)

**1. Get the data**

1. Go to https://get-energy-performance-data.communities.gov.uk and download the bulk file of **domestic** certificates for England and Wales (a zip of about 7.8 GB).
2. Extract only the two files we use into the same folder as the notebook:
   ```bash
   unzip domestic-csv.zip certificates-2025.csv certificates-2026.csv
   ```
   The address fields in this data are covered by Royal Mail and Ordnance Survey terms. The notebook removes them straight away.

**2. Set up Python**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install matplotlib seaborn shap jupyter ipykernel
```

**3. Run it**

Open `LDS7003M_EPC_CO2_Regression.ipynb` in VS Code or Jupyter, pick the `.venv` kernel and choose **Run All**. It takes about 10–15 minutes on a laptop.

What it does, in order:

1. Reads the 2025 file in chunks, keeps England only, removes private and leaking columns, takes a 200,000-row sample.
2. Handles missing values.
3. Cleans the target (CO₂ ≤ 0 and the top 0.1% removed) and applies a log transform.
4. EDA: correlations and plots.
5. Feature engineering (build year, fuel groups, keyword flags, ratings 1–5).
6. One-hot encoding and an 80/20 train/test split.
7. Compares Linear Regression, SVR, Random Forest and Gradient Boosting with 5-fold cross-validation.
8. RFE (top 25 features) and GridSearch tuning.
9. Final model on the test set, permutation importance.
10. Bias check by tenure, building age and fuel.
11. What-if retrofit simulation.
12. Checks the model on 2026 certificates.
13. SHAP plots.
14. Saves `epc_model.joblib` for the app.

---

## Running the app

### What you need

`app.py` and `epc_model.joblib` in the same folder. If `epc_model.joblib` is missing, run the notebook first: its last cell creates it.

### How to start it

1. Open a terminal in the project folder and activate the virtual environment:
   ```bash
   source .venv/bin/activate
   ```
2. Install the packages (first time only):
   ```bash
   pip install -r requirements.txt
   ```
3. Start the app:
   ```bash
   streamlit run app.py
   ```
4. It opens in your browser at `http://localhost:8501`. If it asks for an email the first time, just press Enter.
5. To stop it, click in the terminal and press `Ctrl + C`.

---

## Deploying it online

We deployed it on Streamlit Community Cloud (free):

1. Put `app.py`, `epc_model.joblib`, `requirements.txt` and this README in a public GitHub repository. The large CSV files are not needed.
2. Sign in at share.streamlit.io with GitHub and choose **Create app**.
3. Pick the repository, branch `main` and main file `app.py`.
4. Under **Advanced settings**, choose the same Python version used to train the model.
5. Click **Deploy**. Any change pushed to GitHub updates the app automatically.

---

## Using the app

The page has three columns of inputs. Change anything and the results update straight away.

| Section | Inputs |
| --- | --- |
| **The home** | Property type, built form (detached, terrace…), floor area, number of rooms, year built, region |
| **Fabric** | Wall efficiency, walls insulated, cavity walls, pitched roof, loft insulation (mm), % double/triple glazed |
| **Heating** | Main fuel, heating system, heating efficiency, hot water efficiency |

Underneath you get:

- **Predicted CO₂:** the estimate in tonnes per year, and how it compares with a typical home (2.4 t).
- **What would retrofitting save?** A bar chart of the upgrades, biggest saving first.
- **A table** with the new CO₂, the saving in tonnes and in % for each upgrade. If the home already has an upgrade (for example the glazing is already 100%), it says "Already done / no gain".

**Example to try:** a house built in 1900, wall efficiency "Very poor", walls not insulated, 0 mm loft insulation, 20% glazing, gas boiler. Then tick "Walls insulated" and watch the prediction drop.

---

## How the app works

### 1. Loading the model

```python
bundle = joblib.load("epc_model.joblib")
model, COLS, DEFAULTS = bundle["model"], bundle["columns"], bundle["defaults"]
```

The saved file holds three things:

- `model`: the trained Gradient Boosting model.
- `COLS`: the 87 feature names in the exact order the model was trained on. The model needs its inputs in this order.
- `DEFAULTS`: the median value of every feature from the training data.

### 2. Starting from a typical home

```python
row = DEFAULTS.copy()
```

The model needs all 87 features, but the app only asks about the important ones. So it starts with a "typical" home (the medians) and then overwrites the features you set. Anything you don't set stays at the typical value.

### 3. Turning your inputs into features

The inputs are converted the same way we did in the notebook. For example:

```python
row["total_floor_area"] = area
row["walls_energy_eff"] = RATINGS[walls]       # "Very poor"..."Very good" -> 1...5
row["wall_insulated"]   = int(wall_ins)        # tick box -> 1 or 0
row["roof_energy_eff"]  = roof_rating(loft)    # mm of insulation -> a 1-5 rating
```

- Ratings use the same 1–5 scale as the notebook.
- Loft insulation in mm and glazing % are turned into a rating with simple rules (`roof_rating`, `glaze_rating`), since the model was trained with both the number and the rating.
- Categories like property type, region and fuel were one-hot encoded in training. `set_dummy()` sets all columns in that group to 0, then puts a 1 in the one you picked. The first category of each group (Bungalow, Detached, North East, electricity) has no column of its own, because it was dropped with `drop_first=True`. Picking it just leaves every column in the group at 0.

### 4. Making the prediction

```python
def predict(row):
    return float(np.expm1(model.predict(row[COLS].to_frame().T.astype(float))[0]))
```

- `row[COLS]` puts the features in the right order.
- The model predicts log(1 + CO₂), because that's what it was trained on.
- `np.expm1` turns it back into tonnes.

### 5. Working out the savings

```python
upgrades = {
    "Insulate walls": dict(wall_insulated=1, walls_energy_eff=4),
    "Loft insulation 270mm": dict(roof_ins_mm=270, roof_energy_eff=5),
    ...
}
```

For each upgrade, the app copies your home, changes only the features for that upgrade, and predicts again. The saving is the difference between the two predictions.

```python
r[k] = max(r[k], v)    # inside upgraded()
```

This line makes sure an upgrade can only make things better. If your walls are already rated "Good" (4) and the upgrade sets them to 4, nothing changes. Without it, an "upgrade" could lower a rating and make the prediction go up.

"All of the above" applies every upgrade together. The savings don't simply add up, because each upgrade leaves less to save for the next one.

### 6. Showing the results

- `st.metric` shows the predicted CO₂ and the difference from a typical home.
- The bar chart (Altair) shows the upgrades sorted by saving. Upgrades with no gain are left off the chart.
- `st.dataframe` shows the full table.

Streamlit re-runs the whole script from top to bottom every time you change an input. That's why the results update instantly.

---

## Limitations

- These are **model estimates** based on patterns in EPC data, not guaranteed savings. The model finds correlation, not cause and effect.
- The CO₂ figure on an EPC is itself calculated (SAP), not measured from real bills.
- It's **least accurate for solid-fuel and electrically heated homes** (around 18–34% typical error, against about 8% for gas).
- It tends to **predict too low for very high emitters** (above about 10 t/yr).
- Features the app doesn't ask about use typical values, so an unusual home may be predicted less well.
- It's meant to help decide which homes to look at first, not to replace a proper retrofit assessment.

---

## Common problems

| Problem | Fix |
| --- | --- |
| `FileNotFoundError: epc_model.joblib` | Run the last notebook cell to create it, and check it's in the same folder as `app.py`. |
| `ModuleNotFoundError` | The virtual environment isn't active, or the packages aren't installed. Run `source .venv/bin/activate`, then `pip install -r requirements.txt`. |
| Error or warning when loading the model | The scikit-learn version is different from the one used in the notebook. Use the same environment for both. |
| `streamlit: command not found` | Use `python -m streamlit run app.py` instead. |
| Port already in use | Another app is running. Stop it with `Ctrl + C`, or run `streamlit run app.py --server.port 8502`. |
| Online app shows an error | Open **Manage app** (bottom right) to see the logs. Usually a package is missing from `requirements.txt` or the Python version doesn't match. |
