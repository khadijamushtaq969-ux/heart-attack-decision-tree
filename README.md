# ❤️ Heart Attack Prediction – Decision Tree Classifier

An interactive Machine Learning application that predicts heart attack outcomes using a Decision Tree Classifier, built with Python and Streamlit.

## 📌 Project Overview

This project uses a Decision Tree Classification algorithm to predict heart attack outcomes based on patient health-related features.

The model is developed using Scikit-learn and deployed through an interactive Streamlit dashboard where users can enter patient information and view prediction results.

## 🎯 Project Objectives

- Build a Decision Tree Classification model.
- Compare Gini and Entropy splitting criteria.
- Experiment with different maximum depth values.
- Evaluate different minimum samples leaf settings.
- Identify a suitable model configuration.
- Develop an interactive Streamlit application.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit

## 📂 Dataset Information

The project uses the Heart Attack Dataset.

| Dataset Details | Value |
|---|---:|
| Total Records | 303 |
| Total Columns | 14 |
| Input Features | 12 |
| Target Variable | target |

### Input Features

- age
- sex
- cp
- trestbps
- chol
- fbs
- restecg
- exang
- oldpeak
- slope
- ca
- thal

## 🤖 Machine Learning Model

**Algorithm:** Decision Tree Classifier

Two splitting criteria were evaluated:

- Gini
- Entropy

### Final Model Configuration

| Parameter | Value |
|---|---|
| Criterion | Gini |
| Max Depth | 6 |
| Min Samples Leaf | 7 |
| Test Size | 20% |
| Random State | 42 |

## 📊 Model Performance

| Model Configuration | Accuracy |
|---|---:|
| Entropy | 81.97% |
| Gini | 85.25% |
| Final Tuned Model | **88.52%** |

**Final Test Accuracy: 88.52%**

## ✨ Application Features

- Interactive patient information form
- Heart attack prediction
- Prediction probability display
- Model accuracy dashboard
- Feature importance visualization
- Decision Tree visualization
- Classification report
- Dataset preview
- Interactive Streamlit interface

## 🖥️ Application Screenshots

### 1. Dashboard

<img width="956" height="431" alt="image" src="https://github.com/user-attachments/assets/e1d47967-6bd0-486f-92ea-667dd3f3f9ce" />


### 2. Patient Prediction Result

<img width="959" height="430" alt="image" src="https://github.com/user-attachments/assets/dc84748d-8d6e-49ce-9932-8be629bca8ca" />


### 3. Model Analysis

<img width="944" height="431" alt="image" src="https://github.com/user-attachments/assets/6f67bb53-fd5c-4737-a56a-0621e2fa9002" />


### 4. Decision Tree Visualization

<img width="958" height="445" alt="image" src="https://github.com/user-attachments/assets/6c61118e-5dab-41a9-a531-996dc35a2cf4" />


## 📁 Project Structure

```text
heart-attack-decision-tree/
│
├── screenshots/
│   ├── dashboard.png
│   ├── prediction-result.png
│   ├── model-analysis.png
│   └── decision-tree.png
│
├── main.py
├── app.py
├── Heart Attack Data Set.csv
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone Repository

```bash
git clone https://github.com/khadijamushtaq969-ux/heart-attack-decision-tree.git
```

### 2. Navigate to Project Directory

```bash
cd heart-attack-decision-tree
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Streamlit Application

```bash
streamlit run app.py
```

## 📦 Requirements

```text
streamlit
pandas
numpy
scikit-learn
matplotlib
```

## 🚀 Deployment

This application is deployed using **Streamlit Community Cloud**.

- Deployment Platform: Streamlit Community Cloud
- Source Code: GitHub
- Framework: Streamlit

**Live Application:** https://heart-attack-decision-tree-fvjgn8uuv5pjze52jj3fzd.streamlit.app/

## ⚠️ Disclaimer

This project is developed for educational and Machine Learning purposes only. Its predictions are not medical diagnoses and should not be used for clinical decisions.

## 👩‍💻 Author

**Khadija Mushtaq**

- GitHub: [khadijamushtaq969-ux](https://github.com/khadijamushtaq969-ux)
- LinkedIn: [Khadija Mushtaq](https://www.linkedin.com/in/khadijamushtaq-550609381/)

---

⭐ If you find this project interesting, feel free to explore the repository!
