# Churn Cruncher

A credit card customer churn prediction project, started in 2023. The main idea is to split customers into groups with a decision tree, then fit a logistic regression model in each leaf. The project also compares sequential and parallel training of these leaf models.

The newer [evaluation notebook](Code/Churn_Cruncher_Evaluation.ipynb) revisits the original approach and compares it with standard classifiers.

## Results

Test results from `Churn_Cruncher_Evaluation.ipynb`:

| Model | Average precision | ROC-AUC | Accuracy | Churn F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.7301 | 0.9141 | 87.83% | 0.6655 |
| Decision tree (CART) | 0.8357 | 0.9623 | 92.57% | 0.7699 |
| Random forest | 0.9179 | 0.9785 | 94.47% | 0.8243 |
| Gradient boosting | 0.9777 | 0.9945 | 97.24% | 0.9091 |
| Logit leaf hybrid | 0.8829 | 0.9682 | 93.82% | 0.8025 |

Accuracy and F1 above use each model's validation-selected threshold. Average precision summarizes the precision–recall curve and was used for model selection because churn is the smaller class.

The selected hybrid uses 10 predictors, training-only SMOTENC, and a tree with up to 32 leaves and a minimum of 25 samples per leaf. It improves on the standalone tree, while gradient boosting performs best overall.

Parallel fitting did not speed up this small workload. On an Apple Silicon machine with 10 logical CPUs, median fit time over five runs was **0.0962 s sequential** and **0.1122 s with four workers**. Predictions matched in all five paired runs. Timings will vary by machine.

These are held-out rows from one dataset, rather than a test on future customers. The original notebook applies SMOTE before splitting, so its scores and the older report should be read separately from this evaluation.

## Data and work done

The included BankChurners dataset contains 10,127 customers: 8,500 existing customers and 1,627 churned customers (16.07%). There are 19 usable predictors after excluding the customer ID and the two supplied Naive Bayes prediction columns.

- Explored customer demographics, account activity, transactions, and churn patterns.
- Built the original preprocessing workflow with encoding, outlier handling, feature selection, and SMOTE.
- Implemented the decision tree / logistic regression hybrid with sequential and parallel leaf fitting.
- Added a separate evaluation that splits real customer rows before fitting preprocessing or resampling. It compares 8, 10, and 19 predictors, plus no balancing, class weights, undersampling, and SMOTENC.
- Compared the hybrid against logistic regression, CART, random forest, gradient boosting, and a majority baseline.

The evaluation uses stratified training/validation/test splits of 7,088 / 1,519 / 1,520 customers. Model settings are selected with five-fold cross-validation on training data. Decision thresholds are chosen on validation data, then applied to the test set. Churn is the positive class.

## Setup and run

Use Python 3.12. From the project folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r Code/requirements-churn.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

Run the evaluation from the project root and save an executed copy:

```bash
python -m nbconvert --execute --to notebook \
  --ExecutePreprocessor.timeout=600 \
  --output Churn_Cruncher_Evaluation.executed.ipynb \
  --output-dir . Code/Churn_Cruncher_Evaluation.ipynb
```

To work through the cells interactively:

```bash
python -m pip install jupyterlab
python -m jupyterlab Code/Churn_Cruncher_Evaluation.ipynb
```

The evaluation finds `Dataset/BankChurners.csv` when launched from the root or `Code` folder. For another location, set `CHURN_DATASET_PATH` to the CSV path.

## Files

| Path | Contents |
| --- | --- |
| `Code/Churn_Cruncher_Evaluation.ipynb` | Current evaluation, model comparisons, plots, and timing checks |
| `Code/ML_preprocessing_Churning.ipynb` | Original exploration and hybrid model experiments |
| `Code/ml_preprocessing_churning.py` | Python export of the original notebook |
| `Code/requirements-churn.txt` | Dependencies for the current evaluation |
| `Dataset/BankChurners.csv` | Input dataset |
| `Report/` | Original project report |
| `Presentation/` | Original slides in PDF and PowerPoint formats |
| `Research paper/` | Reference papers used for the project |

The original notebook and Python export expect `BankChurners.csv` in the working directory and write intermediate CSV files. They also use Seaborn, which is separate from the current evaluation's dependencies.

## References

- [Al-Najjar et al. (2022), Machine Learning to Develop Credit Card Customer Churn Prediction](https://doi.org/10.3390/jtaer17040077)
- [De Caigny et al. (2018), A new hybrid classification algorithm for customer churn prediction based on logistic regression and decision trees](https://doi.org/10.1016/j.ejor.2018.02.009)
