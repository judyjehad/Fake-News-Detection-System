"""
Data Preparation Utility Script

This script handles the one-time preparation of the fake news dataset:
1. Loading raw data from True.csv and Fake.csv
2. Cleaning and filtering the data
3. Creating balanced train/val/test splits
4. Saving processed data to CSV files

This script should only be run once during initial data preparation.
It is not used during model training.
"""

import logging
import os
import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from emotion import EmotionAnalyzer
import argparse

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def clean_text(text):
    """Clean and normalize text.
    
    Args:
        text (str): Raw text to clean
        
    Returns:
        str: Cleaned text with:
            - Converted to lowercase
            - URLs removed
            - Special characters removed
            - Extra whitespace normalized
    """
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove special characters and extra whitespace
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def load_raw_data(test_mode=False):
    """Load raw data from True.csv and Fake.csv.
    
    Args:
        test_mode (bool): If True, only load 100 samples from each class
        
    Returns:
        tuple: (true_df, fake_df) DataFrames containing real and fake news
    """
    logger.info("Loading datasets...")
    true_df = pd.read_csv('data/True.csv')
    fake_df = pd.read_csv('data/Fake.csv')
    
    if test_mode:
        logger.info("Test mode: Using 100 samples from each class")
        true_df = true_df.sample(n=100, random_state=42)
        fake_df = fake_df.sample(n=100, random_state=42)
    
    return true_df, fake_df

def clean_and_prepare_data(test_mode=False):
    """Clean and prepare the full dataset.
    
    Args:
        test_mode (bool): If True, only process 100 samples from each class
        
    Returns:
        pd.DataFrame: Combined and cleaned dataset
    """
    # Load raw data
    true_df, fake_df = load_raw_data(test_mode)
    
    # Clean articles
    logger.info("Cleaning real news articles...")
    true_df['text'] = true_df['text'].apply(clean_text)
    logger.info("Cleaning fake news articles...")
    fake_df['text'] = fake_df['text'].apply(clean_text)
    
    # Add labels
    logger.info("Adding labels...")
    true_df['label'] = 1  # Real news
    fake_df['label'] = 0  # Fake news
    
    # Combine datasets
    logger.info("Combining datasets...")
    combined_df = pd.concat([true_df, fake_df], ignore_index=True)
    
    # Shuffle the combined dataset
    combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save cleaned dataset
    logger.info("Saving cleaned dataset...")
    combined_df.to_csv('data/cleaned_combined.csv', index=False)
    
    return combined_df

def split_and_save_data(df, test_mode=False):
    """Split data into train/val/test sets and save to files.
    
    Args:
        df (pd.DataFrame): Combined dataset to split
        test_mode (bool): If True, use smaller test size
        
    Returns:
        tuple: (train_df, val_df, test_df) Split datasets
    """
    logger.info("Creating data splits...")
    
    # If in test mode, use smaller test size
    test_size = 0.1 if test_mode else 0.2
    
    # First split: separate out test set
    train_val_df, test_df = train_test_split(
        df, 
        test_size=test_size, 
        random_state=42,
        stratify=df['label']
    )
    
    # Second split: split remaining data into train and validation
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.2,
        random_state=42,
        stratify=train_val_df['label']
    )
    
    # Create splits directory if it doesn't exist
    os.makedirs('data/splits', exist_ok=True)
    
    # Save the splits
    logger.info("Saving dataset splits...")
    train_df.to_csv('data/splits/train.csv', index=False)
    val_df.to_csv('data/splits/val.csv', index=False)
    test_df.to_csv('data/splits/test.csv', index=False)
    
    return train_df, val_df, test_df

def main():
    """Run the full data processing pipeline."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Process the fake news dataset')
    parser.add_argument('--test', action='store_true', help='Run in test mode with 100 samples per class')
    args = parser.parse_args()
    
    # Step 1: Clean and prepare data
    combined_df = clean_and_prepare_data(test_mode=args.test)
    
    # Step 2: Split and save data
    train_df, val_df, test_df = split_and_save_data(combined_df, test_mode=args.test)
    
    # Print statistics
    logger.info("\nDataset Statistics:")
    logger.info(f"Total articles: {len(combined_df)}")
    logger.info(f"Real news: {len(combined_df[combined_df['label'] == 1])}")
    logger.info(f"Fake news: {len(combined_df[combined_df['label'] == 0])}")
    
    logger.info("\nSplit Statistics:")
    logger.info(f"Training set: {len(train_df)} articles")
    logger.info(f"Validation set: {len(val_df)} articles")
    logger.info(f"Test set: {len(test_df)} articles")
    
    logger.info("\nClass Distribution:")
    logger.info("Training set:")
    logger.info(train_df['label'].value_counts(normalize=True))
    logger.info("\nValidation set:")
    logger.info(val_df['label'].value_counts(normalize=True))
    logger.info("\nTest set:")
    logger.info(test_df['label'].value_counts(normalize=True))

if __name__ == '__main__':
    main() 