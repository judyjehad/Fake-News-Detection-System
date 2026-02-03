import torch
import torch.nn as nn
from transformers import DistilBertModel

class BertClassifier(nn.Module):
    """A classifier using DistilBERT embeddings with a simple classification head for fake news classification."""
    
    def __init__(self, bert_model_name='distilbert-base-uncased', hidden_dim=128, dropout=0.1):
        super(BertClassifier, self).__init__()
        
        # DistilBERT layer
        self.bert = DistilBertModel.from_pretrained(bert_model_name)
        self.bert_hidden_size = self.bert.config.hidden_size
        
        # Simple classification head
        self.classifier = nn.Sequential(
            nn.Linear(self.bert_hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)  # Two outputs for binary classification
        )
    
    def forward(self, input_ids, attention_mask):
        # Get DistilBERT embeddings
        bert_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Use [CLS] token representation for classification
        cls_output = bert_outputs.last_hidden_state[:, 0, :]
        
        # Classification
        output = self.classifier(cls_output)
        
        return output 