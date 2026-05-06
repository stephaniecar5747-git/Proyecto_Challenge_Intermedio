# Diagnosis Prediction MLOps Pipeline

## Overview
This project implements an end-to-end Machine Learning pipeline using MLflow for experiment tracking. 
The goal is to train and evaluate a classification model (XGBoost) to predict medical diagnoses.

## Installation & Setup
To get the pipeline running locally, follow these steps:

1. Clone the repository: *bash git clone https://github.com/stephaniecar5747-git/Proyecto_Challenge_Intermedio.git cd your-repo

2. Install Python dependencies: *bash pip install -r requirements.txt

3. Start MLflow UI
In bash:
    mlflow ui
In browser:
    http://127.0.0.1:5000

4. Run the Pipeline: *bash python src/mlops_pipeline.py


## Repository Structure
project/ 
│ 
├── data/ 
│ └── clean_dataset.csv 
│ 
├── notebooks/
│ └── data_extraction.ipynb 
│ 
├── scr/
│ └── preprocessing.py 
│ └── model_training.py 
│ └──  evaluation.py 
│ └── mlops_pipeline.py 
│ 
├── upload_results.py 
├── requirements.txt 
└── README.md