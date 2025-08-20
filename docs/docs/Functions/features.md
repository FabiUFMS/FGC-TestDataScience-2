# FeatureEng Class 

`FeatureEng` is a class designed to perform feature engineering and time series decomposition on appliance usage data. It aggregates raw data, computes statistical features, and extracts seasonal components using classical decomposition and STL decomposition. The processed data is saved as a CSV file for further analysis or modeling.

---

## Visual Workflow

```
+-----------------+
|  Raw Data CSV   |
| date, Appliances|
+--------+--------+
         |
         v
+-----------------+
|   Aggregation   |
|  by delta       |
| Compute mean &  |
| mean differences|
+--------+--------+
         |
         v
+-----------------+       +-----------------+
| Classical Decomp|       | STL Decomp      |
| Remove seasonal |       | Remove seasonal |
| component       |       | component       |
+--------+--------+       +--------+--------+
         \                       /
          \                     /
           v                   v
        +-------------------------+
        |  Feature-Engineered Data|
        |  (Aggregated + Seasonal |
        |   Components)           |
        +-------------------------+
                 |
                 v
        +-------------------------+
        |  Save CSV & Return Data |
        +-------------------------+
```

