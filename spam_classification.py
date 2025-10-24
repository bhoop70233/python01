#!/usr/bin/env python3
"""
Spam/Ham Classification Project

This script demonstrates a complete workflow for text classification:
1. Data creation and loading
2. Data balancing
3. Feature extraction
4. Model training
5. Evaluation
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def create_sample_data():
    """Create sample spam/ham dataset for demonstration"""
    print("Creating sample spam/ham dataset...")

    np.random.seed(42)
    n_samples = 1000

    # Sample text data
    ham_texts = [
        "Hi, how are you doing?",
        "Can we meet tomorrow?",
        "The meeting is scheduled for 3 PM",
        "Please send me the report",
        "Thanks for your help",
        "Have a great day!",
        "I'll call you later",
        "The project is going well",
        "Let's have lunch together",
        "Don't forget the meeting"
    ]

    spam_texts = [
        "URGENT: You've won $1000000! Click here now!",
        "FREE VIAGRA! Limited time offer!",
        "Make money fast from home!",
        "CONGRATULATIONS! You're our lucky winner!",
        "Hot singles in your area!",
        "Lose weight fast with this miracle pill!",
        "Get rich quick! Double your money!",
        "FREE iPhone! Just pay shipping!",
        "Make $5000 a day working from home!",
        "URGENT: Your account has been suspended!"
    ]

    # Create balanced dataset
    ham_data = np.random.choice(ham_texts, size=n_samples//2, replace=True)
    spam_data = np.random.choice(spam_texts, size=n_samples//2, replace=True)

    # Create DataFrame
    data = {
        'Text': np.concatenate([ham_data, spam_data]),
        'Label': ['ham'] * (n_samples//2) + ['spam'] * (n_samples//2)
    }

    df = pd.DataFrame(data)
    return df

def balance_dataset(df):
    """Balance the dataset if needed"""
    print("\n" + "="*50)
    print("DATA PREPROCESSING")
    print("="*50)

    # Check if we need to balance the data
    label_counts = df['Label'].value_counts()
    print(f"Current label distribution:\n{label_counts}")

    # If data is imbalanced, create balanced dataset
    if label_counts['ham'] != label_counts['spam']:
        print("\nBalancing dataset...")
        min_count = min(label_counts['ham'], label_counts['spam'])

        ham_df = df[df['Label'] == 'ham'].sample(n=min_count, random_state=42)
        spam_df = df[df['Label'] == 'spam'].sample(n=min_count, random_state=42)

        balanced_df = pd.concat([ham_df, spam_df]).reset_index(drop=True)
        print(f"Balanced dataset shape: {balanced_df.shape}")
    else:
        balanced_df = df.copy()
        print("Dataset is already balanced!")

    return balanced_df

def map_labels(balanced_df):
    """Map text labels to numeric values"""
    print("\nMapping labels to numeric values...")
    balanced_df["Label"] = balanced_df["Label"].map({"ham": 0, "spam": 1})

    print("Label mapping completed!")
    print(f"New label distribution:\n{balanced_df['Label'].value_counts()}")

    return balanced_df

def extract_features(balanced_df):
    """Extract TF-IDF features from text"""
    print("\n" + "="*50)
    print("FEATURE EXTRACTION")
    print("="*50)

    # Split the data
    X = balanced_df['Text']
    y = balanced_df['Label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")

    # TF-IDF Vectorization
    print("\nCreating TF-IDF features...")
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    print(f"TF-IDF features shape: {X_train_tfidf.shape}")

    return X_train_tfidf, X_test_tfidf, y_train, y_test

def train_and_evaluate_model(X_train_tfidf, X_test_tfidf, y_train, y_test):
    """Train and evaluate the classification model"""
    print("\n" + "="*50)
    print("MODEL TRAINING AND EVALUATION")
    print("="*50)

    # Train Naive Bayes classifier
    print("Training Naive Bayes classifier...")
    nb_classifier = MultinomialNB()
    nb_classifier.fit(X_train_tfidf, y_train)

    # Make predictions
    y_pred = nb_classifier.predict(X_test_tfidf)

    # Evaluate the model
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

    # Confusion Matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    return nb_classifier, y_pred, cm

def visualize_results(balanced_df, cm):
    """Create visualizations of the results"""
    print("\nCreating visualizations...")

    plt.figure(figsize=(12, 5))

    # Confusion Matrix Heatmap
    plt.subplot(1, 2, 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Ham', 'Spam'],
                yticklabels=['Ham', 'Spam'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    # Label Distribution
    plt.subplot(1, 2, 2)
    balanced_df['Label'].value_counts().plot(kind='bar')
    plt.title('Label Distribution')
    plt.xlabel('Label (0=Ham, 1=Spam)')
    plt.ylabel('Count')

    plt.tight_layout()
    plt.show()

def main():
    """Main workflow"""
    print("SPAM/HAM CLASSIFICATION PROJECT")
    print("="*60)

    # Step 1: Create sample data
    df = create_sample_data()

    # Display basic info
    print(f"Dataset shape: {df.shape}")
    print(f"Label distribution:\n{df['Label'].value_counts()}")
    print("\nFirst few rows:")
    print(df.head())

    # Step 2: Balance the dataset
    balanced_df = balance_dataset(df)

    # Step 3: Map labels to numeric values
    balanced_df = map_labels(balanced_df)

    # Step 4: Extract features
    X_train_tfidf, X_test_tfidf, y_train, y_test = extract_features(balanced_df)

    # Step 5: Train and evaluate model
    model, y_pred, cm = train_and_evaluate_model(X_train_tfidf, X_test_tfidf, y_train, y_test)

    # Step 6: Visualize results
    visualize_results(balanced_df, cm)

    print("\n" + "="*60)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("="*60)

    return model, balanced_df

if __name__ == "__main__":
    # Run the complete workflow
    model, balanced_df = main()

    # Now you can use balanced_df for further analysis
    print(f"\nFinal balanced_df shape: {balanced_df.shape}")
    print("You can now use balanced_df for additional analysis!")


