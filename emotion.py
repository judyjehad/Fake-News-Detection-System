from transformers import pipeline, AutoTokenizer
import torch

class EmotionAnalyzer:
    def __init__(self):
        """Initialize the emotion analyzer with the DistilRoBERTa model."""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = "j-hartmann/emotion-english-distilroberta-base"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.emotion_classifier = pipeline(
            "text-classification",
            model=self.model_name,
            top_k=None,
            device=self.device
        )
    
    def truncate_text(self, text, max_length=512):
        """
        Truncate text to fit model's maximum length.
        
        Args:
            text (str): Text to truncate
            max_length (int): Maximum number of tokens
            
        Returns:
            str: Truncated text
        """
        tokens = self.tokenizer.encode(text, max_length=max_length, truncation=True)
        return self.tokenizer.decode(tokens, skip_special_tokens=True)
    
    def analyze_emotion(self, text):
        """
        Analyze the emotion in a given text.
        
        Args:
            text (str): The text to analyze
            
        Returns:
            list: List of dictionaries containing emotion labels and scores
        """
        try:
            # Truncate text if needed
            text = self.truncate_text(text)
            
            # Get emotion predictions
            emotions = self.emotion_classifier(text)
            
            # Sort emotions by score in descending order
            emotions = sorted(emotions[0], key=lambda x: x['score'], reverse=True)
            
            return emotions
        except Exception as e:
            print(f"Error analyzing emotion: {str(e)}")
            return None
    
    def get_top_emotion(self, text):
        """
        Get the top emotion for a given text.
        
        Args:
            text (str): The text to analyze
            
        Returns:
            dict: Dictionary containing the top emotion label and score
        """
        emotions = self.analyze_emotion(text)
        if emotions:
            return emotions[0]
        return None

def main():
    # Example usage
    analyzer = EmotionAnalyzer()
    
    # Test texts
    test_texts = [
        "I am so happy to see you!",
        "This is terrible news.",
        "I'm feeling a bit anxious about the exam.",
        "What a wonderful surprise!"
    ]
    
    print("Testing emotion analysis:")
    print("-" * 50)
    
    for text in test_texts:
        print(f"\nText: {text}")
        emotions = analyzer.analyze_emotion(text)
        if emotions:
            print("Emotions detected:")
            for emotion in emotions:
                print(f"- {emotion['label']}: {emotion['score']:.3f}")
        print("-" * 50)

if __name__ == "__main__":
    main() 