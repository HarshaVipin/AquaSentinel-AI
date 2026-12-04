# 💧 AquaSentinel AI

### AI-Powered Water Quality Monitoring, Analysis and Contamination Risk Prediction System

## About the Project

AquaSentinel AI is a machine learning-based water quality analysis system designed to predict water potability using nine water quality parameters.

The project aims to support **UN Sustainable Development Goal 6 – Clean Water and Sanitation** by demonstrating how artificial intelligence can assist in water quality analysis.

## Features

- Water potability prediction using Machine Learning
- Analysis of nine water quality parameters
- Water quality dataset visualization
- Comparison of multiple ML algorithms
- Confusion matrix visualization
- Classification report
- Feature importance analysis
- AquaAssist educational AI chatbot

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Botpress

## Machine Learning

The project evaluates multiple algorithms, including:

- Random Forest
- Decision Tree
- Extra Trees
- Logistic Regression

Random Forest was selected based on the model evaluation.

## Project Structure

```text
AquaSentinel-AI/
├── app.py
├── train_model.py
├── aquasentinel_knowledge.txt
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── water_potability.csv
└── models/
    ├── water_quality_model.pkl
    ├── model_comparison.csv
    ├── confusion_matrix.csv
    ├── classification_report.csv
    ├── feature_importance.csv
    └── best_model_name.txt
```

## Installation and Execution

1. Clone this repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Navigate to the project folder:

```bash
cd AquaSentinel-AI
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Train the machine learning model:

```bash
python train_model.py
```

5. Run the application:

```bash
streamlit run app.py
```

## Future Scope

- Integration with real-time water quality sensors
- IoT-based water monitoring
- Improved machine learning accuracy
- Larger and more diverse datasets
- Advanced contamination analysis

## Disclaimer

AquaSentinel AI is an educational machine learning prototype. Its predictions are experimental and are not certified drinking-water safety assessments. Laboratory testing is necessary to determine whether water is safe for consumption.

## Sustainable Development Goal

**SDG 6 – Clean Water and Sanitation**

The project demonstrates the potential use of machine learning in supporting water quality monitoring and awareness.