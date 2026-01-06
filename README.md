# Classifying Fraudulent Transactions in Financial Data Using Machine Learning

This project aims to predict fraudulent transactions in financial data using machine learning models. The dataset contains transaction data, including features like **transaction amount**, **time**, and **device information**, with a target variable indicating whether a transaction is fraudulent. The notebook applies multiple models such as **Logistic Regression**, **Random Forest**, and **XGBoost** to classify fraudulent and non-fraudulent transactions. Techniques like **Monte Carlo Cross-Validation** and **Stratified Shuffle Split** are used to ensure the models' robustness and generalizability.

## **Research Questions**
1. How can machine learning models predict fraudulent transactions with a high degree of accuracy and recall, especially in highly imbalanced datasets?
2. Which features are the most influential in predicting fraud, and how can we interpret these using model explainability techniques?
3. How do various models like **Logistic Regression**, **Random Forest**, and **XGBoost** compare in terms of performance and stability?

## **Dataset Details**
- **Name:** Financial Transaction Dataset for Fraud Detection
- **Source:** Kaggle - The dataset contains information on credit card transactions, labeled as **fraudulent** or **non-fraudulent**.
- **Contributors:** Data includes various features, such as transaction amounts, times, device information, and transaction IDs.

## **Libraries Used**
- **pandas** for data manipulation and preprocessing.
- **matplotlib** and **seaborn** for data visualization.
- **scikit-learn** for machine learning models and evaluation metrics.
- **xgboost** for gradient boosting models.
- **imbalanced-learn** for handling class imbalance and over-sampling.

## **Steps Performed in the Notebook**
1. **Import Libraries:** The necessary libraries for data manipulation, model building, and evaluation are imported.
2. **Data Preprocessing:**
   - The dataset is loaded and missing values are handled.
   - Categorical variables are encoded, and numerical features are scaled.
3. **Feature Engineering:**
   - New features are created based on the time and transaction amount to improve model performance.
4. **Model Training and Evaluation:**
   - **Logistic Regression**, **Random Forest**, and **XGBoost** models are trained on the transaction data.
   - The models are evaluated using metrics like **accuracy**, **precision**, **recall**, **F1-score**, and **ROC AUC**.
5. **Hyperparameter Tuning:** RandomizedSearchCV is used to find the best hyperparameters for the models.
6. **Cross-Validation:** **Monte Carlo Cross-Validation** is used for robust model validation, ensuring that the models' performance is not overly sensitive to any single training/test split.
7. **Model Comparison:** Compare the performance of different models based on cross-validation results and model interpretability.

## **How to Run the Notebook**
1. Clone the repository to your local machine.
2. Install the required libraries:
   ```bash
   pip install pandas matplotlib seaborn scikit-learn xgboost  imbalanced-learn
   ```
3. Download the **Financial Fraud Dataset** or use your own dataset of transaction data.
4. Open the notebook in **Jupyter Notebook** or **Google Colab**.
5. Execute all the cells to perform data preprocessing, model training, and evaluation.

## **Results**
This project demonstrates the ability of machine learning models to predict fraudulent transactions with high accuracy and recall. **XGBoost** outperforms **Logistic Regression** and **Random Forest** in terms of performance, especially in dealing with imbalanced data. **SHAP analysis** provides insights into which features (e.g., **transaction amount**, **device** type) are most indicative of fraud.

## **Contributions**
Feel free to contribute by:
- Adding new machine learning models for fraud detection.
- Improving feature engineering techniques to enhance model performance.
- Enhancing model interpretability with additional explainability methods.

## **License**
This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.
