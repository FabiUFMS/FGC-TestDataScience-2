# Model Class 

`Model` is a Python class for time series regression using a Random Forest regressor.  
It provides methods for feature preparation, model training, and performance evaluation on appliance energy consumption data.  

The class handles lag feature creation, time-based feature extraction, cyclical transformations, model training, KPI calculation, and visualization.

---

## Visual Workflow

```
+-----------------+
|  Processed Data |
| CSV with TS Feats|
+--------+--------+
         |
         v
+-------------------------+
| Feature Engineering     |
| - Lag Features          |
| - Time Features         |
| - Cyclical Transform    |
+--------+----------------+
         |
         v
+-------------------------+
| Train/Test Split        |
| Last 100 values for test|
+--------+----------------+
         |
         v
+-------------------------+
| Train Random Forest     |
| Regressor               |
+--------+----------------+
         |
         v
+-------------------------+
| Generate Predictions    |
| Compute Errors & KPIs   |
+--------+----------------+
         |
         v
+-------------------------+
| Visualize & Save        |
| - Plot                  |
| - Model (pickle)        |
| - Results CSV           |
| - KPIs CSV              |
+-------------------------+
```

---


