# Predicting Delayed Dental Care Using Machine Learning

This repository contains the code and report for a research project analyzing delayed dental care using the 2023 National Health Interview Survey (NHIS) Sample Adult file.

## Project overview

The project uses Python to clean and analyze NHIS public-use survey data, create a binary target for delayed dental care, perform exploratory analysis, and compare machine learning models including Logistic Regression, Random Forest, XGBoost, and LightGBM.

## Repository contents

```text
code/
  delayed_dental_care_analysis.py      # Clean Python analysis pipeline
  original_colab_code_export.pdf       # Original Colab export of the analysis code
report/
  Report_3.docx                        # Project report
requirements.txt                       # Python dependencies
```

## Data note

The raw NHIS dataset is not included in this repository. Download the 2023 NHIS Sample Adult public-use file from the CDC/NCHS NHIS portal and place it in a local `data/` folder as:

```text
data/adult23.csv
```

Then run:

```bash
python code/delayed_dental_care_analysis.py --data data/adult23.csv --output outputs
```

## Methods summary

The analysis includes:

- Data cleaning and valid-response filtering
- Label engineering for delayed dental care
- Exploratory data analysis and crosstabs
- Logistic regression with odds ratios and p-values
- Class imbalance handling with SMOTE
- Model comparison using Logistic Regression, Random Forest, XGBoost, and LightGBM
- Stratified cross-validation
- Feature importance and visualization outputs

## Publication note

This repository contains supporting analysis code and report materials only. The final publisher-formatted article PDF is not included here because journal copyright and sharing rules may restrict redistribution.
