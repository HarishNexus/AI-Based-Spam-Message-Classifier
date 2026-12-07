## AI-BASED SPAM MESSAGE CLASSIFIER 📩 

## 1. Project Overview

The AI-Based Spam Message Classifier is a Machine Learning application that identifies whether an SMS message is Spam or Normal.

The application uses Natural Language Processing (NLP) techniques to analyze text messages and classify them automatically. It helps users identify suspicious and unwanted messages.

## 2. Problem Statement

Nowadays, people receive many unwanted and suspicious SMS messages. Some messages contain fake offers, lottery notifications, and misleading reward claims.

Manually identifying every suspicious message is difficult. This project provides a simple Machine Learning solution to classify SMS messages as Spam or Normal.

## 3. Objectives

- Identify spam and normal SMS messages.
- Apply Machine Learning for text classification.
- Reduce manual effort in identifying unwanted messages.
- Evaluate the model using performance metrics.
- Provide a simple interface for user input and prediction.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Scikit-learn | Machine Learning |
| TF-IDF | Text feature extraction |
| Logistic Regression | Classification algorithm |
| Streamlit (if implemented) | Web interface |

## 5. Methodology

The project follows these steps:

1. Dataset Collection – Collect SMS messages with Spam and Normal labels.
2. Data Splitting – Divide the dataset into training and testing sets.
3. Text Vectorization – Convert text messages into numerical features using TF-IDF.
4. Model Training – Train the Logistic Regression classifier.
5. Prediction – Classify new messages as Spam or Normal.
6. Evaluation – Measure model performance using evaluation metrics.

### Workflow

Dataset → Train-Test Split → TF-IDF Vectorization → Logistic Regression → Prediction → Evaluation

## 6. Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

The actual evaluation results are generated when the Python program runs.

## 7. Demo and Execution

### Installation

Install the required library:

```bash
pip install scikit-learn
```

### Run the application

```bash
python main.py
```

### Example Input

```text
Congratulations! Claim your free prize now.
```

### Expected Output

```text
Prediction: Spam
Warning: Suspicious message detected!
```

Another example:

```text
Are you coming to college today?
```

Expected prediction:

```text
Prediction: Normal
```

## 8. Error Handling

The application handles invalid inputs such as:

- Empty messages.
- Very short messages.
- Messages containing only numbers or symbols.
- Messages exceeding the input length limit.

Suitable error messages are displayed to guide the user.

## 9. Limitations

- The model uses a small educational dataset.
- It may not identify newly developed spam techniques.
- Messages containing spelling mistakes may be classified incorrectly.
- Mixed-language messages may produce inaccurate predictions.
- A normal message containing suspicious keywords may be falsely classified as spam.

The model's prediction is not guaranteed to be correct.

## 10. Ethical Considerations

- User messages should be handled responsibly.
- Personal information, passwords, and OTPs should not be collected or stored unnecessarily.
- Predictions should not be treated as guaranteed security decisions.
- Users should independently verify suspicious messages.
- The model should be evaluated fairly using suitable and representative datasets.

## 11. Future Enhancements

- Increase the dataset size.
- Support Tamil and other regional languages.
- Develop a web-based interface.
- Improve classification accuracy using larger datasets.
- Add email and phishing message detection.

## 12. Conclusion

The AI-Based Spam Message Classifier demonstrates how Artificial Intelligence and Machine Learning can be used to identify unwanted SMS messages.

By combining TF-IDF Vectorization and Logistic Regression, the application classifies messages into Spam and Normal categories. This project helped develop practical knowledge of text processing, model training, prediction, and evaluation.

## 13. GitHub Repository

**Repository URL:** Add your GitHub repository link here.
