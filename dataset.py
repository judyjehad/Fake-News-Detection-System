import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import DistilBertTokenizer
import numpy as np

def load_train_data():
    """Loads the training dataset from the pre-split CSV file."""
    df = pd.read_csv('data/splits/train.csv')
    # Convert text column to string and handle NaN values
    df['text'] = df['text'].astype(str)
    df['text'] = df['text'].replace('nan', '')
    return df

def load_val_data():
    """Loads the validation dataset from the pre-split CSV file."""
    df = pd.read_csv('data/splits/val.csv')
    # Convert text column to string and handle NaN values
    df['text'] = df['text'].astype(str)
    df['text'] = df['text'].replace('nan', '')
    return df

def load_test_data():
    """Loads the test dataset from the pre-split CSV file."""
    df = pd.read_csv('data/splits/test.csv')
    # Convert text column to string and handle NaN values
    df['text'] = df['text'].astype(str)
    df['text'] = df['text'].replace('nan', '')
    return df

def tokenize_texts(texts, tokenizer, max_length):
    """Tokenizes a list of texts using the provided BERT tokenizer."""
    # Convert all inputs to strings and replace NaN with empty strings
    cleaned_texts = [str(text) if pd.notna(text) else "" for text in texts]
    
    return tokenizer(
        cleaned_texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )

class NewsDataset(Dataset):
    """Custom PyTorch Dataset to return tokenized input_ids, attention_mask, and labels."""
    
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

if __name__ == '__main__':
    # Test data loading
    print("Loading datasets...")
    train_df = load_train_data()
    val_df = load_val_data()
    test_df = load_test_data()
    
    # Print dataset statistics
    print("\nDataset Statistics:")
    print(f"Training set: {len(train_df)} articles")
    print(f"Validation set: {len(val_df)} articles")
    print(f"Test set: {len(test_df)} articles")
    
    # Print class distribution
    print("\nClass Distribution:")
    print("Training set:")
    print(train_df['label'].value_counts(normalize=True))
    print("\nValidation set:")
    print(val_df['label'].value_counts(normalize=True))
    print("\nTest set:")
    print(test_df['label'].value_counts(normalize=True)) 