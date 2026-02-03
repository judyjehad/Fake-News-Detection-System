import torch
import pandas as pd
import numpy as np
from transformers import DistilBertTokenizer
from model import BertClassifier
from dataset import tokenize_texts
from lime.lime_text import LimeTextExplainer
import argparse

def load_model(model_path):
    """Load the trained model."""
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
    
    # Initialize model with correct architecture
    model = BertClassifier(bert_model_name='distilbert-base-uncased', hidden_dim=128)
    
    # Load model state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model

def predict(model, tokenizer, text, device):
    """Make a prediction for a single text."""
    # Tokenize the text
    encoding = tokenize_texts([text], tokenizer, max_length=256)
    
    # Move to device
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    
    # Make prediction
    with torch.no_grad():
        output = model(input_ids, attention_mask)
        prediction = (output > 0.5).int().item()
        confidence = output.item()
    
    return prediction, confidence

def batch_predict(model, tokenizer, texts, device):
    """Make predictions for a batch of texts."""
    # Tokenize the texts
    encodings = tokenize_texts(texts, tokenizer, max_length=256)
    
    # Move to device
    input_ids = encodings['input_ids'].to(device)
    attention_mask = encodings['attention_mask'].to(device)
    
    # Make predictions
    with torch.no_grad():
        outputs = model(input_ids, attention_mask)
        predictions = (outputs > 0.5).int().cpu().numpy()
        confidences = outputs.cpu().numpy()
    
    return predictions, confidences

def explain_with_lime(model, tokenizer, text, device):
    """Explain model prediction using LIME."""
    # Move model to CPU for LIME explanation to avoid memory issues
    model_cpu = model.cpu()
    
    # Initialize LIME explainer with fewer samples
    explainer = LimeTextExplainer(class_names=["Fake", "Real"])
    
    def predict_proba(texts):
        """Helper function to get probability predictions for LIME."""
        # Tokenize texts
        encodings = tokenize_texts(texts, tokenizer, max_length=128)  # Reduced max_length
        
        # Get predictions (already on CPU)
        with torch.no_grad():
            outputs = model_cpu(encodings['input_ids'], encodings['attention_mask'])
            probs = outputs.numpy()
        
        # Return probabilities in format expected by LIME [fake_prob, real_prob]
        return np.hstack([1 - probs, probs])
    
    try:
        # Generate explanation with fewer samples
        exp = explainer.explain_instance(
            text, 
            predict_proba, 
            num_features=10,
            num_samples=100  # Reduced number of samples
        )
        return exp
    finally:
        # Move model back to original device
        model.to(device)

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Evaluate model on test data')
    parser.add_argument('--num_articles', type=int, default=100,
                      help='Number of articles to process (default: 100)')
    parser.add_argument('--random_seed', type=int, default=42,
                      help='Random seed for sampling articles (default: 42)')
    args = parser.parse_args()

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
    
    # Load the trained model
    print('Loading model...')
    model = load_model('checkpoints/best_model.pt')
    model.to(device)
    
    # Initialize tokenizer
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    
    # Load test data
    print('Loading test data...')
    test_df = pd.read_csv('data/splits/test.csv')
    
    # Sample articles if needed
    if args.num_articles < len(test_df):
        print(f'Sampling {args.num_articles} articles from test set...')
        test_df = test_df.sample(n=args.num_articles, random_state=args.random_seed)
    
    # Prepare test data
    test_articles = test_df['text'].tolist()
    true_labels = test_df['label'].tolist()
    
    print("\nMaking predictions on test articles:")
    print(f"Processing {len(test_articles)} articles")
    print(f"Class distribution: {test_df['label'].mean():.1%} real news")
    print("-" * 80)
    
    # Make predictions on each article
    correct = 0
    for i, (article, true_label) in enumerate(zip(test_articles, true_labels), 1):
        prediction, confidence = predict(model, tokenizer, article, device)
        result = "REAL" if prediction == 1 else "FAKE"
        actual = "REAL" if true_label == 1 else "FAKE"
        is_correct = prediction == true_label
        correct += int(is_correct)
        
        print(f"\nArticle {i}/{len(test_articles)}:")
        print(f"Actual: {actual}")
        print(f"Prediction: {result} (Confidence: {confidence:.2%})")
        print(f"Correct: {'✓' if is_correct else '✗'}")
        print(f"Text: {article[:200]}...")  # Print first 200 characters
        
        # Generate LIME explanation for each article
        print("\nGenerating LIME explanation...")
        try:
            exp = explain_with_lime(model, tokenizer, article, device)
            print("\nLIME Explanation:")
            print("=" * 50)
            print("Top features that influenced the prediction:")
            print("-" * 50)
            for feat, weight in exp.as_list():
                print(f"{feat}: {weight:.4f}")
            print("\nPrediction probabilities:")
            print(f"Fake: {exp.predict_proba[0]:.4f}")
            print(f"Real: {exp.predict_proba[1]:.4f}")
            print("=" * 50)
        except Exception as e:
            print(f"Error generating LIME explanation: {str(e)}")
        
        print("-" * 80)
    
    # Print overall accuracy
    accuracy = correct / len(test_articles)
    print(f"\nOverall accuracy: {accuracy:.2%}")

if __name__ == '__main__':
    main() 