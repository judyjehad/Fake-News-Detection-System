from textblob import TextBlob
import re
from collections import defaultdict

class PsychologicalAnalyzer:
    def __init__(self):
        # Define patterns for different psychological cues
        self.patterns = {
            'personal_pronouns': r'\b(I|me|my|mine|you|your|yours|we|us|our|ours)\b',
            'negation': r'\b(not|never|no|none|nothing|neither|nor|nowhere|hardly|barely|scarcely|doesn\'t|don\'t|didn\'t|isn\'t|aren\'t|wasn\'t|weren\'t|hasn\'t|haven\'t|hadn\'t|won\'t|wouldn\'t|can\'t|couldn\'t|shouldn\'t|mustn\'t)\b',
            'certainty': r'\b(always|never|definitely|certainly|absolutely|must|should|will|shall|have to|need to|got to)\b',
            'clickbait': r'\b(you won\'t believe|shocking truth|hidden from you|secret revealed|what they don\'t want you to know|mind-blowing|unbelievable|shocking|amazing|incredible|never before seen|exclusive|breaking|urgent|critical|must read|must see|you need to know|you must see|you won\'t believe what happens next)\b'
        }
        
        # Compile regex patterns
        self.compiled_patterns = {
            category: re.compile(pattern, re.IGNORECASE)
            for category, pattern in self.patterns.items()
        }
    
    def analyze_text(self, text):
        """
        Analyze text for psychological cues and sentiment.
        
        Args:
            text (str): The text to analyze
            
        Returns:
            dict: Dictionary containing sentiment and psychological cue analysis
        """
        # Get sentiment analysis
        sentiment = self._analyze_sentiment(text)
        
        # Get psychological cues
        cues = self._find_psychological_cues(text)
        
        return {
            'sentiment': sentiment,
            'psychological_cues': cues
        }
    
    def _analyze_sentiment(self, text):
        """Analyze sentiment using TextBlob."""
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        
        # Determine sentiment label
        if polarity > 0.1:
            label = "Positive"
        elif polarity < -0.1:
            label = "Negative"
        else:
            label = "Neutral"
        
        return {
            'polarity': polarity,
            'label': label
        }
    
    def _find_psychological_cues(self, text):
        """Find psychological cues in the text."""
        cues = defaultdict(list)
        
        # Find matches for each pattern
        for category, pattern in self.compiled_patterns.items():
            matches = pattern.findall(text)
            if matches:
                # Convert matches to lowercase and remove duplicates
                unique_matches = list(set(match.lower() for match in matches))
                cues[category] = unique_matches
        
        return dict(cues)

def get_sentiment_emoji(polarity):
    """Get emoji based on sentiment polarity."""
    if polarity > 0.1:
        return "😊"
    elif polarity < -0.1:
        return "😞"
    else:
        return "😐"

def get_cue_category_emoji(category):
    """Get emoji for psychological cue category."""
    emojis = {
        'personal_pronouns': '👤',
        'negation': '❌',
        'certainty': '💯',
        'clickbait': '🎯'
    }
    return emojis.get(category, '•') 