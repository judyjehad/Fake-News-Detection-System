import sys
import torch

# Patch to fix RuntimeError: Tried to instantiate class '__path__._path'
if "torch.classes" in sys.modules:
    del sys.modules["torch.classes"]

import streamlit as st
from transformers import DistilBertTokenizer
from model import BertClassifier
from dataset import tokenize_texts
from lime.lime_text import LimeTextExplainer
from emotion import EmotionAnalyzer
from psychological_analysis import PsychologicalAnalyzer, get_sentiment_emoji, get_cue_category_emoji
import numpy as np
import asyncio
import nest_asyncio
import os
import re

# Set environment variable to disable event loop check
os.environ['STREAMLIT_SERVER_HEADLESS'] = 'true'

# Handle event loop for Python 3.10+
try:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
except Exception as e:
    print(f"Warning: Could not set event loop: {e}")

# Apply nest_asyncio to allow nested event loops
try:
    nest_asyncio.apply()
except Exception as e:
    print(f"Warning: Could not apply nest_asyncio: {e}")

# Set page config
st.set_page_config(
    page_title="Explainable Fake News Detector",
    page_icon="📰",
    layout="wide"
)

def truncate_text(text, max_sentences=4):
    """Truncate text to a maximum number of sentences using regex."""
    # Split on period followed by space or newline
    sentences = re.split(r'[.!?]+[\s\n]+', text)
    # Filter out empty sentences and join the first max_sentences
    valid_sentences = [s.strip() for s in sentences if s.strip()]
    return '. '.join(valid_sentences[:max_sentences]) + ('.' if valid_sentences else '')

# Load model and tokenizer
@st.cache_resource
def load_model_and_tokenizer():
    try:
        # Force CPU usage for stability
        device = torch.device("cpu")
        st.info("Using CPU device for stability")
        
        # Load model
        checkpoint = torch.load('checkpoints/best_model.pt', map_location=device)
        model = BertClassifier(bert_model_name='distilbert-base-uncased', hidden_dim=128)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        model.to(device)
        
        # Load tokenizer
        tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        
        # Initialize analyzers
        emotion_analyzer = EmotionAnalyzer()
        psychological_analyzer = PsychologicalAnalyzer()
        
        return model, tokenizer, device, emotion_analyzer, psychological_analyzer
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None, None, None, None

def predict(text, model, tokenizer):
    """Make a prediction for the given text."""
    try:
        # Tokenize text
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
        
        # Get model prediction
        with torch.no_grad():
            outputs = model(inputs['input_ids'], inputs['attention_mask'])
            probs = torch.softmax(outputs, dim=1)[0]  # Apply softmax to get probabilities
            return probs.numpy()  # Return numpy array of probabilities
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        return None

def explain_with_lime(text, model, tokenizer, num_samples=50):
    """Generate LIME explanation for the prediction."""
    try:
        # Truncate text to first 4 sentences for faster processing
        truncated_text = truncate_text(text)
        
        # Create LIME explainer
        explainer = LimeTextExplainer(class_names=['Fake', 'Real'])
        
        # Define prediction function for LIME
        def predictor(texts):
            # Tokenize texts
            inputs = tokenizer(texts, return_tensors="pt", truncation=True, max_length=512, padding=True)
            
            # Get model predictions
            with torch.no_grad():
                outputs = model(inputs['input_ids'], inputs['attention_mask'])
                probs = torch.softmax(outputs, dim=1)
                return probs.numpy()
        
        # Generate explanation with specified number of samples
        exp = explainer.explain_instance(
            truncated_text, 
            predictor, 
            num_features=10,
            num_samples=num_samples
        )
        
        # Get explanation data
        explanation_data = []
        for feat, weight in exp.as_list():
            explanation_data.append({
                'feature': feat,
                'weight': weight,
                'color': 'green' if weight > 0 else 'red'
            })
        
        return explanation_data
    except Exception as e:
        st.error(f"Error generating explanation: {str(e)}")
        return None

def main():
    st.title("Fake News Detector")
    st.write("Enter a news article to check if it's real or fake.")
    
    # Load model and tokenizer
    model, tokenizer, device, emotion_analyzer, psychological_analyzer = load_model_and_tokenizer()
    if model is None or tokenizer is None or emotion_analyzer is None or psychological_analyzer is None:
        st.error("Failed to load model. Please check if the model file exists.")
        return
    
    # Text input
    text = st.text_area("Enter news article text:", height=200)
    
    # Summary toggle
    use_summary = st.checkbox("Analyze summary only (for faster results)", value=True)
    
    # LIME configuration
    st.sidebar.markdown("### LIME Configuration")
    num_samples = st.sidebar.slider(
        "Number of LIME samples",
        min_value=10,
        max_value=100,
        value=50,
        step=10,
        help="Controls how many permutations of the text LIME will analyze to understand the model's behavior. "
             "Higher values give more reliable explanations but take longer to compute. "
             "The number of highlighted words/phrases will remain constant (10 most important features)."
    )
    
    if st.button("Analyze"):
        if text:
            # Prepare text for analysis
            text_to_analyze = truncate_text(text) if use_summary else text
            
            # Make prediction
            probs = predict(text_to_analyze, model, tokenizer)
            if probs is not None:
                # Get prediction and confidence
                fake_prob = probs[0]
                real_prob = probs[1]
                prediction = "REAL" if real_prob > fake_prob else "FAKE"
                confidence = real_prob if prediction == "REAL" else fake_prob
                
                # Display prediction
                st.markdown("### Prediction")
                if prediction == "REAL":
                    st.markdown(f"<h2 style='color: green;'>REAL NEWS ✅</h2>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<h2 style='color: red;'>FAKE NEWS ❌</h2>", unsafe_allow_html=True)
                
                # Display confidence
                st.markdown(f"### Confidence: {confidence:.1%}")
                
                st.markdown("---")
                
                # Create three columns for prediction details
                col1, col2, col3 = st.columns(3)
                
                # Display class probabilities in first column
                with col1:
                    st.markdown("### Class Probabilities")
                    st.markdown(f"**Fake:** {fake_prob:.1%}")
                    st.markdown(f"**Real:** {real_prob:.1%}")
                
                # Display emotion analysis in second column
                with col2:
                    st.markdown("### Emotion Analysis")
                    emotions = emotion_analyzer.analyze_emotion(text_to_analyze)
                    if emotions:
                        # Define emotion icons
                        emotion_icons = {
                            "joy": "😊", "fear": "😱", "neutral": "😐",
                            "sadness": "😢", "anger": "😡", "disgust": "🤢",
                            "surprise": "😲", "trust": "🤝", "anticipation": "🤔",
                            "disappointment": "😞", "acceptance": "🤗", "optimism": "🌞",
                            "caring": "💖", "excitement": "🤩", "amusement": "😂",
                            "grief": "😔", "love": "💕", "hate": "💔",
                            "fear": "😱", "neutral": "😐",
                            "sadness": "😢", "anger": "😡", 
                        }
                        # Display top 3 emotions with icons
                        for emotion in emotions[:3]:
                            label = emotion['label'].lower()
                            emoji = emotion_icons.get(label, '')
                            st.markdown(f"**{emoji} {label.capitalize()}:** {emotion['score'] * 100:.1f}%")
                    else:
                        st.warning("Could not analyze emotions in the text.")
                
                # Display LIME explanation in third column
                with col3:
                    st.markdown("### Explanation")
                    explanation = explain_with_lime(text_to_analyze, model, tokenizer, num_samples)
                    if explanation:
                        # Split explanation items into two columns
                        col3_1, col3_2 = st.columns(2)
                        mid_point = len(explanation) // 2
                        
                        with col3_1:
                            for item in explanation[:mid_point]:
                                color = "green" if item['weight'] > 0 else "red"
                                st.markdown(f"<div style='background-color: {color}20; padding: 5px; margin: 2px; border-radius: 5px;'>"
                                          f"<span style='color: {color};'>{item['feature']}</span>"
                                          f"</div>", unsafe_allow_html=True)
                        
                        with col3_2:
                            for item in explanation[mid_point:]:
                                color = "green" if item['weight'] > 0 else "red"
                                st.markdown(f"<div style='background-color: {color}20; padding: 5px; margin: 2px; border-radius: 5px;'>"
                                          f"<span style='color: {color};'>{item['feature']}</span>"
                                          f"</div>", unsafe_allow_html=True)
                    else:
                        st.warning("Could not generate explanation.")
                
                # Add psychological and sentiment analysis section
                with st.expander("🧠 Psychological & Sentiment Analysis", expanded=True):
                    # Get psychological analysis
                    analysis = psychological_analyzer.analyze_text(text_to_analyze)
                    
                    # Create two columns for sentiment and psychological analysis
                    col1, col2 = st.columns(2)
                    
                    # Display sentiment analysis in first column
                    with col1:
                        st.markdown("### Sentiment Analysis")
                        sentiment = analysis['sentiment']
                        sentiment_emoji = get_sentiment_emoji(sentiment['polarity'])
                        st.markdown(f"**{sentiment_emoji} Overall Sentiment:** {sentiment['label']} ({sentiment['polarity']:.2f})")
                        
                        # Add a progress bar for sentiment intensity
                        sentiment_intensity = abs(sentiment['polarity'])
                        st.progress(sentiment_intensity)
                        st.markdown(f"*Sentiment Intensity: {sentiment_intensity:.2f}*")
                    
                    # Display psychological cues in second column
                    with col2:
                        st.markdown("### Psychological Cues")
                        cues = analysis['psychological_cues']
                        
                        if not any(cues.values()):
                            st.info("No significant psychological cues detected.")
                        else:
                            # Display each cue category with its emoji
                            for category, matches in cues.items():
                                if matches:
                                    emoji = get_cue_category_emoji(category)
                                    category_name = category.replace('_', ' ').title()
                                    st.markdown(f"**{emoji} {category_name}:**")
                                    # Display matches in a clean format with bullet points
                                    for match in matches:
                                        st.markdown(f"• `{match}`")
        else:
            st.warning("Please enter some text to analyze.")

if __name__ == "__main__":
    main() 