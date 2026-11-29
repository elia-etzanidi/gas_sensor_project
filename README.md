# Gas Sensor Array Time-Series Forecasting (PySpark & TensorFlow)

An end-to-end **Big Data & Machine Learning pipeline** analyzing **3.84M+ raw records** (expanded to **~53.8M sensor-level observations**) from a 14-sensor Metal Oxide (MOX) gas sensor array (`R1`–`R14`) under dynamic CO exposure, humidity, temperature, and heater-voltage modulation.

Built to demonstrate scalable distributed ETL with **PySpark**, statistical time-series diagnostics, and a controlled benchmark between **Spark MLlib Random Forest** and **TensorFlow/Keras GRU** models.

---

## Tech Stack

- **Big Data & ETL:** PySpark (`SparkSession`, Window functions, `stack` unpivoting, Accumulators, Parquet)
- **Time-Series Analysis:** `statsmodels` (STL Decomposition, ACF/PACF, Augmented Dickey-Fuller test)
- **Machine Learning:** Spark MLlib (`VectorAssembler`, `StandardScaler`, `RandomForestRegressor`)
- **Deep Learning:** TensorFlow / Keras (`GRU`, `tf.data.Dataset` out-of-core Parquet streaming, `EarlyStopping`)
- **Data & Visualization:** Pandas, NumPy, Matplotlib, Seaborn

---

## Pipeline Architecture

1. **Ingestion & Unpivoting (`PySpark`)**
   - Loads 13 raw CSV recordings (`3,843,160` rows) and validates schema & missing/NaN counts (0 missing values).
   - Reshapes wide sensor readings (`R1`–`R14`) into long format (`53.8M+` rows) and normalizes per-sensor timestamps onto a 5-minute grid.
2. **Distributed Analytics & EDA**
   - Computes per-sensor resistance statistics, thresholded CO aggregations, Spark Accumulator counts (`CO > 10 ppm` & `Humidity < 30%`), and 25-minute tumbling window averages.
   - Visualizes distributions and outlier behavior via boxplots and KDE histograms.
3. **Time-Series Diagnostics & Feature Engineering**
   - Applies **STL Decomposition** (`period=12`) and **ACF/PACF** on residuals; **ADF test** confirms stationarity (`stat = -8.8023`, `p = 2.10e-14`).
   - Engineers domain and lag features: `Temp_Diff`, `Heater_Phase`, `CO_Rolling_25min`, `lag_1`, and `lag_13`.
   - Performs a strict chronological per-sensor **70% / 20% / 10%** train/validation/test split (`37.66M` / `10.76M` / `5.38M` rows) exported to **Parquet**.
4. **Modeling & Evaluation**
   - **Spark MLlib Pipeline:** `VectorAssembler` → `StandardScaler` → `RandomForestRegressor` (`50` trees, `maxDepth=10`) trained across the full distributed training split.
   - **Deep Learning (GRU):** Built both an out-of-core `tf.data.Dataset` Parquet streaming generator (`window_size=5`, `clipnorm=1.0`) and per-sensor log-scaled `GRU(64)` models evaluated individually across all 14 sensors.

---

## Benchmark Results (Test Set Across 14 Sensors)

| Model | Mean MAE (MOhm) | Mean RMSE (MOhm) | Mean R² (± Std) | Best Sensor R² | Train Time | Inference Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Spark MLlib Random Forest** | **3.3766** | **7.2539** | **0.9208 ± 0.0294** | `0.9532` (`R9`) | 1,614.83s (all sensors) | 31.23s (all sensors) |
| **Per-Sensor GRU (Keras)** | 13.0068 | 19.0947 | 0.4057 ± 0.3233 | `0.7655` (`R12`) | 1,425.06s / sensor | 9.69s / sensor |

**Key Takeaway:** With engineered lag and heater-phase features, the distributed **Random Forest** achieved `R² > 0.88` on every sensor (mean `0.9208`) while training once on all 37.66M rows—substantially outperforming the lightweight per-sensor GRU (`window_size=5`) in both accuracy and scalability.

---

## Repository Structure

```text
gas_sensor_project/
├── data/                        # 13 raw MOX gas sensor CSV files (20160930–20161016)
├── mox_project_pipeline.ipynb   # End-to-end PySpark ETL, EDA, time-series analysis & ML/DL notebook
└── README.md
```

---

## Running the Notebook

1. **Create a Python environment & install dependencies** (Python 3.11+, Java 17+ for Spark):
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install pyspark pandas numpy matplotlib seaborn statsmodels scikit-learn tensorflow pyarrow jupyter
   ```
2. **Launch Jupyter and run `mox_project_pipeline.ipynb`:**
   ```bash
   jupyter notebook mox_project_pipeline.ipynb
   ```
   > **Note:** Parquet splits generated during execution are written to `data_splits/` (gitignored due to size).
