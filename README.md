https://alinaderiii.github.io/Precision-Agriculture-Yield-Forecasting-Smart-Farming/

# Precision-Agriculture-Yield-Forecasting-Smart-Farming
Smart Farming Crop Yield Analysis &amp; Predictive Modeling using environmental, agronomic &amp; IoT data.   Explored key drivers (NDVI, Irrigation, Fertilizer), built regression models (XGBoost best) and disease classification. Full EDA, preprocessing, and future-ready pipeline for precision agriculture.  Higher National Diploma in Data Science Project.

# 🌱 Smart Farming Crop Yield Prediction

**Precision Agriculture using IoT & Machine Learning**  
**Crop Yield Forecasting & Disease Classification**

![License](https://img.shields.io/badge/License-MIT-green)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)

---

## 📋 Project Overview

This project analyzes smart farming data to uncover key drivers of crop yield and build accurate predictive models. It integrates environmental, agronomic, and geospatial factors to support **precision agriculture** and improve food security.

**🎯 Main Objectives**
- Identify factors affecting yield (soil, weather, management practices)
- Build robust regression models for yield prediction
- Classify crop disease status for early intervention
- Provide actionable insights for farmers and policymakers

**🏆 Best Model**: XGBoost Regressor (highest R² and lowest error)

---

## ✨ Key Features

- Comprehensive EDA with interactive visualizations
- Feature engineering (growth duration, NDVI analysis)
- Robust preprocessing pipeline (scaling + encoding)
- Regression modeling (Linear, Random Forest, XGBoost)
- Crop disease classification (Multi-class)
- Overfitting analysis & model complexity curves
- Model serialization for production deployment

---

## 📊 Dataset

- **Source**: Simulated Smart Farming Dataset (2024 Season)
- **Records**: 500 farms
- **Target**: `yield_kg_per_hectare`
- **Features**: Soil moisture, pH, temperature, rainfall, NDVI, crop type, irrigation, fertilizer, disease status, etc.

---

## 🏆 Model Performance Highlights

- Strong correlation between **NDVI** and yield
- Drip & Sprinkler irrigation significantly outperform manual/no irrigation
- Severe disease status has major negative impact
- XGBoost achieved the best generalization on test set

---

## 📁 Repository Structure

Smart-Farming-Crop-Yield/
├── data/
├── notebooks/
│   ├── Smart_Farming_Advanced_EDA.ipynb
│   └── Smart_Farming_Advanced_Modeling.ipynb
├── reports/
│   ├── Smart_Farming_Advanced_EDA.html
│   └── Smart_Farming_Advanced_Modeling.html
├── portfolio.html                 # Beautiful single-page portfolio
├── images/
├── requirements.txt
└── README.md


---

## 🚀 How to Run

1. Clone the repo
2. `pip install -r requirements.txt`
3. Open notebooks in Jupyter Notebook/Colab

---

## 🔍 Key Insights

- NDVI index and soil moisture are the strongest yield predictors
- Smart irrigation methods (Drip/Sprinkler) significantly boost output
- Early disease detection can prevent major yield losses
- The dataset shows realistic but controlled relationships suitable for modeling

---

## 🛠 Technologies

- **Core**: Python, Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Modeling**: Scikit-learn, XGBoost
- **Deployment Ready**: Joblib serialization

---

## 📬 Contact & Portfolio

- LinkedIn: [Your Profile]
- Kaggle: [Your Kaggle]
- Full Interactive Portfolio: [GitHub Pages Link]

---

**⭐ Star this repo if you're interested in Smart Agriculture & Data Science!**

**Made with ❤️ for Sustainable Farming**

