# Appliances Energy Prediction

The objective of this project is to build a regression model to predict the energy consumption of household appliances using the [Appliances Energy Prediction dataset](https://www.kaggle.com/datasets/loveall/appliances-energy-prediction). 

The project explores different modeling approaches, evaluates model performance, and highlights potential next steps for improvement.

---

## ⚙️ Installation & Usage

1. **Clone the repository**

   ```bash
   git clone https://github.com/FabiUFMS/FGC-TestDataScience-2.git
   ```
2. **Create the virtual environment:**
	```powershell
	python -m venv 0_venv_forecast
	```

3. **Activate the virtual environment:**
	```powershell
	.\0_venv_forecast\Scripts\Activate
	```

	After activation, you will see the environment name at the beginning of the command line.

4. **Install the dependencies:**
	```powershell
	pip install -r requirements.txt
	```

5. **Run the main script**

   ```bash
   cd functions
   python train_predict.py
   ```

6. **Check results**
   The trained model and evaluation metrics will be stored in the `models/` folder.
<br>

7. **When finished, deactivate the environment:**
	```powershell
	deactivate
	```

---

## 📂 Project Structure

```
├── data
│   ├── processed    # Processed/cleaned data
│   └── raw          # Original raw data
│
├── docs             # MkDocs folder
│
├── functions        # Isolated functions used across the project
│
├── models           # Model metrics and trained model
│
├── notebooks        # Ordered notebooks: EDA,  model testing
│   ├── data         # Data outputs generated from notebooks
│   └── html         # Notebooks exported as HTML

```

---

## 📊 Project Workflow

1. **Exploratory Data Analysis (EDA)** – Understanding time series patterns.
2. **Feature Engineering** – Data cleaning and feature selection.
3. **Model Training & Evaluation** – Testing different machine learning models.
4. **Reporting** – Storing results, metrics, and visualizations.

---


## Notes by the Author
- All functions and notebooks are documented.
- I apologize if I missed any comments in Portuguese. 
- Honestly, this was a very challenging case for me, especially because I have never worked with time series directly in a professional or production environment, only at a personal curiosity level or in some technical cases. I apologize if I deviated too much from the original scope or did something really wrong. Thanks!
