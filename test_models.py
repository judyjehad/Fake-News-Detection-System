import pandas as pd
import torch
from model import BertClassifier
from transformers import DistilBertTokenizer
from dataset import tokenize_texts
from emotion import EmotionAnalyzer
import random
from tqdm import tqdm
import numpy as np
from collections import defaultdict
from transformers import AutoTokenizer
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report, ConfusionMatrixDisplay

def load_test_data(n_samples=None):
    """Load test data from the pre-split test.csv file."""
    try:
        # Load test dataset
        test_df = pd.read_csv('data/splits/test.csv')
        
        # If n_samples is specified, sample that many articles
        if n_samples is not None:
            test_df = test_df.sample(n=n_samples, random_state=42)
        
        return test_df
    except Exception as e:
        print(f"Error loading test data: {str(e)}")
        return None

def load_models():
    """Load the trained model, tokenizer, and emotion analyzer."""
    try:
        # Force CPU usage for stability
        device = torch.device("cpu")
        print("Using CPU device for stability")
        
        # Load model
        checkpoint = torch.load('checkpoints/best_model.pt', map_location=device)
        model = BertClassifier(bert_model_name='distilbert-base-uncased', hidden_dim=128)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        model.to(device)
        
        # Load tokenizer
        tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        
        # Initialize emotion analyzer
        emotion_analyzer = EmotionAnalyzer()
        
        return model, tokenizer, device, emotion_analyzer
    except Exception as e:
        print(f"Error loading models: {str(e)}")
        return None, None, None, None

def predict_fake_news(model, tokenizer, text, device):
    """Make a prediction for a single text."""
    try:
        # Tokenize the text
        encoding = tokenize_texts([text], tokenizer, max_length=256)
        
        # Move to device
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        
        # Make prediction with softmax
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs, dim=1)[0]
            predicted_class = torch.argmax(probs).item()
            confidence = probs[predicted_class].item() * 100
        
        return predicted_class, confidence, probs[1].item()  # Return probability of positive class
    except Exception as e:
        print(f"Error making prediction: {str(e)}")
        return None, None, None

def analyze_emotions(emotion_analyzer, text):
    """Analyze emotions in the text and return top emotions."""
    try:
        emotions = emotion_analyzer.analyze_emotion(text)
        if emotions:
            return emotions[:3]  # Return top 3 emotions
        return None
    except Exception as e:
        print(f"Error analyzing emotions: {str(e)}")
        return None

def plot_roc_curve(y_true, y_scores):
    """Plot ROC curve and save it as an image."""
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    # Create the plot
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    
    # Save the plot
    plt.savefig('roc_curve.png')
    plt.close()
    
    return roc_auc, thresholds

def plot_confusion_matrix(y_true, y_pred, threshold=0.5):
    """Plot and save confusion matrix."""
    # Convert probabilities to binary predictions using threshold
    y_pred_binary = (y_pred >= threshold).astype(int)
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred_binary)
    
    # Create the plot
    plt.figure(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Fake', 'Real'])
    disp.plot(cmap='Blues')
    plt.title(f'Confusion Matrix (threshold = {threshold:.2f})')
    
    # Save the plot
    plt.savefig('confusion_matrix.png')
    plt.close()
    
    return cm

def evaluate_with_threshold(y_true, y_scores, threshold=0.5):
    """Evaluate model performance with a custom threshold."""
    # Convert probabilities to binary predictions
    y_pred = (y_scores >= threshold).astype(int)
    
    # Calculate metrics
    report = classification_report(y_true, y_pred, target_names=['Fake', 'Real'])
    
    return report

def main():
    # Load test data
    print("Loading test data...")
    test_data = load_test_data(n_samples=None)  # Load all test samples
    if test_data is None:
        return
    
    # Remove any rows with NaN values
    test_data = test_data.dropna(subset=['text', 'label'])
    print(f"Processing {len(test_data)} valid articles...")
    
    # Load models
    print("Loading models...")
    model, tokenizer, device, emotion_analyzer = load_models()
    if model is None or tokenizer is None or emotion_analyzer is None:
        return
    
    # Initialize results storage
    results = []
    emotion_counts = defaultdict(int)
    y_true = []
    y_scores = []
    
    # Process each article
    print("\nProcessing articles...")
    for idx, row in tqdm(test_data.iterrows(), total=len(test_data)):
        try:
            text = str(row['text'])  # Convert to string to handle any numeric values
            true_label = int(row['label'])  # Ensure label is integer
            
            # Get fake news prediction
            pred_class, confidence, prob_real = predict_fake_news(model, tokenizer, text, device)
            if pred_class is None:
                continue
            
            # Store true labels and scores for evaluation
            y_true.append(true_label)
            y_scores.append(prob_real)
            
            # Get emotion analysis
            emotions = analyze_emotions(emotion_analyzer, text)
            
            # Store results
            result = {
                'text': text[:100] + '...' if len(text) > 100 else text,  # Store first 100 chars for reference
                'true_label': 'REAL' if true_label == 1 else 'FAKE',
                'predicted_label': 'REAL' if pred_class == 1 else 'FAKE',
                'confidence': confidence,
                'correct': (pred_class == true_label),
                'top_emotions': emotions
            }
            results.append(result)
            
            # Update emotion counts
            if emotions:
                for emotion in emotions:
                    emotion_counts[emotion['label']] += 1
        except Exception as e:
            print(f"\nError processing article {idx}: {str(e)}")
            continue
    
    if not results:
        print("No valid results to evaluate.")
        return
    
    # Convert lists to numpy arrays for evaluation
    y_true = np.array(y_true)
    y_scores = np.array(y_scores)
    
    print("\n=== Model Evaluation ===")
    
    # Calculate and display metrics
    correct_predictions = sum(1 for r in results if r['correct'])
    accuracy = (correct_predictions / len(results)) * 100
    print(f"\nFake News Detection:")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Correct predictions: {correct_predictions}/{len(results)}")
    
    # Plot ROC curve and get AUC score
    roc_auc, thresholds = plot_roc_curve(y_true, y_scores)
    print(f"\nROC AUC Score: {roc_auc:.4f}")
    print("ROC curve saved as 'roc_curve.png'")
    
    # Plot confusion matrix
    cm = plot_confusion_matrix(y_true, y_scores)
    print("\nConfusion Matrix:")
    print(cm)
    print("Confusion matrix saved as 'confusion_matrix.png'")
    
    # Print classification report
    print("\nClassification Report:")
    report = evaluate_with_threshold(y_true, y_scores)
    print(report)
    
    # Emotion analysis summary
    if emotion_counts:
        print("\nEmotion Analysis:")
        print("Top emotions across all articles:")
        for emotion, count in sorted(emotion_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / len(results)) * 100
            print(f"- {emotion}: {count} articles ({percentage:.1f}%)")
    
    # Save detailed results to CSV
    results_df = pd.DataFrame(results)
    results_df.to_csv('model_test_results.csv', index=False)
    print("\nDetailed results saved to 'model_test_results.csv'")

if __name__ == "__main__":
    main() 