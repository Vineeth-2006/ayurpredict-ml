# AyurPredict — Explainable AI Herb Recommender

![Screenshot Placeholder](screenshot_placeholder.png)

AyurPredict is a paper-publishable, explainable Machine Learning application bridging ancient Ayurvedic traditions with modern data science. It actively analyzes 17 physiological and lifestyle factors to generate holistic, customized herbal recommendations mapping strictly to established Ayurvedic remedies.

By leveraging a Random Forest ensemble mathematically mapped via game-theoretical SHAP (SHapley Additive exPlanations) visualizations, this framework completely opens the "Black Box" of traditional ML—allowing users and clinical practitioners to visibly understand exactly *why* each ingredient was prescribed based on individual clustered symptom density.

## 🚀 How to Run

1. **Clone the repository and enter the directory:**
    ```bash
    cd ayurvedic_herb_recommender
    ```

2. **Install the pinned environment dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3. **Launch the Botanical Streamlit GUI:**
    ```bash
    streamlit run app.py
    ```
    *The application will boot on your local network, mapping directly to `http://localhost:8501/`.*

## 📂 Project Structure

```text
ayurvedic_herb_recommender/
│
├── app.py                      # Main Streamlit Application UI/UX layer
├── config.py                   # Centralized filepath and hyperparameter config
├── requirements.txt            # Locked PIP dependencies for reproducible environments
├── setup_project.py            # Scaffold testing generator script
├── data_inspect.txt            # Raw diagnostics
├── README.md                   # Project documentation
│
├── src/                        # Data Engineering Pipelines
│   ├── generate_data.py        
│   ├── preprocess.py           
│   ├── train.py                
│   └── predict.py              
│
├── models/                     # Compiled Neural and Tree Models
│   ├── random_forest_best.pkl
│   ├── xgb_model_best.pkl
│   └── model_summary.json      # Extracted scoring dictionary
│
├── data/                       # Local Storage
│   ├── raw/                    # Initial CSV payloads
│   ├── clean/                  # Pre-processed tabular iterations
│   └── artifacts/              # StandardScaler splits and XAI `.npy` matrices 
│
└── reports/                    # Global Insight Graphics
    ├── confusion_matrix_rf.png
    ├── cv_results.csv
    └── final_metrics.json
```

## 🧠 Methodology & XAI
*   **Dimensionality**: 200 initial testing rows engineered out to 30 composite sub-scores.
*   **Champion Architecture**: Stratified 10-Fold GridSearched `RandomForestClassifier`.
*   **Front-End Design Language**: Custom Botanical Glassmorphism injecting SVG aesthetics and Plotly diagnostics directly into Streamlit parameters.
