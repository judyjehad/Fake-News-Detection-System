import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
import os
import argparse
from transformers import DistilBertTokenizer
from dataset import load_train_data, load_val_data, tokenize_texts, NewsDataset
from model import BertClassifier

def train_model(model, train_loader, val_loader, device, epochs=10):
    """Trains the model and evaluates it on the validation set each epoch."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    
    # Create directory for saving models if it doesn't exist
    os.makedirs('checkpoints', exist_ok=True)
    
    best_val_f1 = 0
    train_losses = []
    val_f1_scores = []
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        # Training loop
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{epochs} [Train]')
        for batch in train_pbar:
            # Move batch to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].long().to(device)  # Convert to long for CrossEntropyLoss
            
            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        print(f'Epoch {epoch + 1} - Average training loss: {avg_train_loss:.4f}')
        
        # Validation
        val_f1 = evaluate_model(model, val_loader, device)
        val_f1_scores.append(val_f1)
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            # Move model to CPU before saving
            model_cpu = model.cpu()
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model_cpu.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
            }, 'checkpoints/best_model.pt')
            # Move model back to device
            model.to(device)
            print(f'New best model saved with F1 score: {val_f1:.4f}')
        
        # Save checkpoint every 2 epochs
        if (epoch + 1) % 2 == 0:
            # Move model to CPU before saving
            model_cpu = model.cpu()
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model_cpu.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
            }, f'checkpoints/checkpoint_epoch_{epoch + 1}.pt')
            # Move model back to device
            model.to(device)
    
    # Save training history
    history = {
        'train_losses': train_losses,
        'val_f1_scores': val_f1_scores
    }
    torch.save(history, 'checkpoints/training_history.pt')
    
    return best_val_f1

def evaluate_model(model, val_loader, device):
    """Runs the model on the validation set and prints accuracy or F1 score."""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Evaluating'):
            # Move batch to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels']
            
            outputs = model(input_ids, attention_mask)
            preds = torch.argmax(outputs, dim=1).cpu()
            
            all_preds.extend(preds.numpy())
            all_labels.extend(labels.numpy())
    
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    
    print(f'Validation Accuracy: {accuracy:.4f}')
    print(f'Validation F1 Score: {f1:.4f}')
    
    return f1

if __name__ == '__main__':
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train the fake news detection model')
    parser.add_argument('--test', action='store_true', help='Run in test mode with fewer epochs')
    args = parser.parse_args()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load pre-split datasets
    print("Loading datasets...")
    train_df = load_train_data()
    val_df = load_val_data()
    
    # Drop rows with NaN values in text column
    train_df = train_df.dropna(subset=['text']).reset_index(drop=True)
    val_df = val_df.dropna(subset=['text']).reset_index(drop=True)

    # Test mode: run a tiny, fast training loop to validate the pipeline end-to-end.
    # This is mainly to produce a usable checkpoint quickly (e.g., for the Streamlit app).
    if args.test:
        train_n = min(512, len(train_df))
        val_n = min(256, len(val_df))
        train_df = train_df.sample(n=train_n, random_state=42).reset_index(drop=True)
        val_df = val_df.sample(n=val_n, random_state=42).reset_index(drop=True)
        print(f"[TEST MODE] Using {len(train_df)} train rows and {len(val_df)} val rows")
    
    # Initialize tokenizer
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    max_length = 128 if args.test else 512
    
    # Tokenize texts
    print("Tokenizing texts...")
    train_encodings = tokenize_texts(train_df['text'].tolist(), tokenizer, max_length)
    val_encodings = tokenize_texts(val_df['text'].tolist(), tokenizer, max_length)
    
    # Create datasets
    train_dataset = NewsDataset(train_encodings, train_df['label'].tolist())
    val_dataset = NewsDataset(val_encodings, val_df['label'].tolist())
    
    # Create dataloaders
    batch_size = 32 if args.test else 8
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # Initialize model
    model = BertClassifier()
    model.to(device)
    
    # Train model
    print("Starting training...")
    epochs = 1 if args.test else 3  # Use fewer epochs in test mode
    best_val_f1 = train_model(model, train_loader, val_loader, device, epochs=epochs)
    print(f"\nTraining completed! Best validation F1 score: {best_val_f1:.4f}") 