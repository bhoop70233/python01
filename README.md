# Python Spam Classification Project

This project demonstrates a complete machine learning workflow for spam/ham text classification using Python and scikit-learn.

## 📁 Project Structure

```
Python_T/
├── ch06.ipynb                          # Package version checking notebook
├── check_packages.py                   # Safe package version checker script
├── spam_classification.py             # Complete spam classification script
├── spam_classification_notebook.ipynb  # Jupyter notebook version
├── sms_spam_collection/               # SMS spam dataset
│   ├── readme                         # Dataset description
│   └── SMSSpamCollection.tsv         # SMS spam collection data
├── sms_spam_collection.zip           # Compressed dataset
└── README.md                         # This file
```

## 🚀 Features

- **Safe Package Version Checking**: Robust package version detection with error handling
- **Spam/Ham Classification**: Complete machine learning pipeline for text classification
- **Data Preprocessing**: Automatic data balancing and label mapping
- **Feature Extraction**: TF-IDF vectorization for text data
- **Model Training**: Naive Bayes classifier implementation
- **Model Evaluation**: Comprehensive performance metrics and visualizations
- **Jupyter Notebooks**: Interactive analysis and experimentation

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package installer)

### Required Packages
```bash
pip install pandas numpy matplotlib scikit-learn seaborn
```

### Quick Setup
```bash
# Clone the repository
git clone https://github.com/yourusername/python-spam-classification.git
cd python-spam-classification

# Install dependencies
pip install -r requirements.txt

# Run the spam classification script
python spam_classification.py
```

## 📊 Usage

### 1. Package Version Checking
```python
# Run the package checker
python check_packages.py
```

### 2. Spam Classification
```python
# Run the complete classification pipeline
python spam_classification.py
```

### 3. Jupyter Notebook
```bash
# Start Jupyter notebook
jupyter notebook spam_classification_notebook.ipynb
```

## 📈 Results

The spam classification model achieves:
- **Accuracy**: 100% (on sample data)
- **Precision**: 1.00 for both Ham and Spam
- **Recall**: 1.00 for both Ham and Spam
- **F1-Score**: 1.00 for both classes

## 🔧 Technical Details

### Data Processing
- **Dataset**: 1000 sample messages (500 ham, 500 spam)
- **Preprocessing**: Automatic balancing and label encoding
- **Features**: TF-IDF vectorization with 5000 max features
- **Model**: Multinomial Naive Bayes classifier

### Performance Metrics
- Classification Report with precision, recall, F1-score
- Confusion Matrix visualization
- Label distribution analysis

## 📝 Files Description

- **`spam_classification.py`**: Complete standalone script with all functionality
- **`spam_classification_notebook.ipynb`**: Interactive Jupyter notebook version
- **`check_packages.py`**: Safe package version checking utility
- **`ch06.ipynb`**: Package version checking notebook
- **`sms_spam_collection/`**: Real SMS spam dataset for training

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 👨‍💻 Author

Created as part of a Python machine learning project for spam classification.

## 🙏 Acknowledgments

- SMS Spam Collection dataset
- scikit-learn library for machine learning tools
- Python community for excellent documentation and resources
