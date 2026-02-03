import torch
from torch.utils.data import DataLoader
from transformers import DistilBertTokenizer
from dataset import load_and_prepare_data, split_data, tokenize_texts, NewsDataset
from model import BertClassifier
from train import train_model, evaluate_model

def main():
    # Set device for MacBook Silicon
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS (Metal Performance Shaders) device")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA device")
    else:
        device = torch.device("cpu")
        print("Using CPU device")
    
    # Load and prepare data
    print('Loading and preparing data...')
    df = load_and_prepare_data('data/True.csv', 'data/Fake.csv')
    
    # Take a smaller subset for faster training
    df = df.sample(n=5000, random_state=42)  # Using 5000 samples
    print(f'Using {len(df)} samples for training')
    
    # Split data into train, validation, and test sets
    print('Splitting data into train, validation, and test sets...')
    train_df, val_df, test_df = split_data(df)
    print(f'Train set size: {len(train_df)}')
    print(f'Validation set size: {len(val_df)}')
    print(f'Test set size: {len(test_df)}')
    
    # Initialize tokenizer
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    
    # Tokenize texts with shorter max_length
    print('Tokenizing texts...')
    train_encodings = tokenize_texts(train_df['text'].tolist(), tokenizer, max_length=128)
    val_encodings = tokenize_texts(val_df['text'].tolist(), tokenizer, max_length=128)
    test_encodings = tokenize_texts(test_df['text'].tolist(), tokenizer, max_length=128)
    
    # Create datasets
    train_dataset = NewsDataset(train_encodings, train_df['label'].tolist())
    val_dataset = NewsDataset(val_encodings, val_df['label'].tolist())
    test_dataset = NewsDataset(test_encodings, test_df['label'].tolist())
    
    # Create dataloaders with larger batch size for GPU
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)
    test_loader = DataLoader(test_dataset, batch_size=32)
    
    # Initialize model
    print('Initializing model...')
    model = BertClassifier()
    model.to(device)
    
    # Train model
    print('Starting training...')
    train_model(model, train_loader, val_loader, device, epochs=10)
    
    # Evaluate on test set
    print('\nEvaluating on test set...')
    test_f1 = evaluate_model(model, test_loader, device)
    print(f'Final test F1 score: {test_f1:.4f}')
    
    print('Training and evaluation completed!')

if __name__ == '__main__':
    main() 