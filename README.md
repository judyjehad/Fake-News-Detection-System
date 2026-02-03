# Fake News Detection System

This project implements a fake news detection system using DistilBERT for text classification. The system processes news articles and classifies them as either real or fake news.

## Dataset

The project uses the "Fake and Real News Dataset" from Kaggle:
- [Dataset Link](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
- Contains two CSV files: `Fake.csv` and `True.csv`
- Each file contains news articles with their respective labels

## Project Structure

```
.
├── data/                  # Data directory
│   ├── True.csv          # Real news dataset
│   ├── Fake.csv          # Fake news dataset
│   └── splits/           # Processed data splits
│       ├── train.csv     # Training set
│       ├── val.csv       # Validation set
│       └── test.csv      # Test set
├── checkpoints/          # Saved model checkpoints
├── data_utils.py         # Data processing utilities
├── dataset.py           # Dataset loading and tokenization
├── model.py             # Model architecture
├── train.py             # Training script
├── app.py              # Streamlit web interface
├── predict.py          # Inference script
├── test_models.py      # Model evaluation script
├── emotion.py          # Emotion analysis module
├── psychological_analysis.py  # Psychological cues detection
├── main.py             # Main application entry point
├── requirements.txt     # Project dependencies
└── README.md           # Project documentation
```

## File Descriptions

### Core Processing Files

#### data_utils.py
- **Purpose**: Data preprocessing and preparation
- **Key Functions**:
  - `clean_text()`: Removes URLs, special characters, and normalizes text
  - `clean_and_prepare_data()`: Processes raw data from CSV files
  - `split_and_save_data()`: Creates balanced train/val/test splits
- **Technologies**: pandas, numpy, scikit-learn

#### dataset.py
- **Purpose**: Dataset handling and tokenization
- **Key Components**:
  - `NewsDataset` class: PyTorch Dataset implementation
  - `tokenize_texts()`: BERT tokenization with padding
  - Data loading functions for train/val/test sets
- **Technologies**: PyTorch, transformers (DistilBERT)

#### model.py
- **Purpose**: Neural network architecture
- **Key Components**:
  - `FakeNewsClassifier`: DistilBERT-based classification model
  - Custom classification head
  - Forward pass implementation
- **Technologies**: PyTorch, transformers

#### train.py
- **Purpose**: Model training and evaluation
- **Key Features**:
  - Training loop with validation
  - Learning rate scheduling
  - Model checkpointing
  - Metrics tracking (accuracy, F1, precision, recall)
- **Technologies**: PyTorch, tqdm, transformers

### Analysis and Interface Files

#### emotion.py
- **Purpose**: Emotion analysis of news articles
- **Key Features**:
  - Emotion detection using DistilRoBERTa
  - Emotion intensity scoring
  - Top emotion extraction
- **Technologies**: transformers, torch

#### psychological_analysis.py
- **Purpose**: Detection of manipulative language patterns
- **Key Features**:
  - Personal pronoun detection
  - Certainty word analysis
  - Negation pattern detection
  - Clickbait phrase identification
- **Technologies**: NLTK, TextBlob

#### app.py
- **Purpose**: Streamlit web interface
- **Key Features**:
  - Real-time article analysis
  - Interactive visualization
  - LIME explanations
  - Emotion and psychological analysis display
- **Technologies**: Streamlit, LIME, Plotly

#### predict.py
- **Purpose**: Model inference and prediction
- **Key Features**:
  - Single article prediction
  - Batch prediction support
  - Confidence scoring
  - LIME explanation generation
- **Technologies**: PyTorch, LIME

#### test_models.py
- **Purpose**: Model evaluation and testing
- **Key Features**:
  - Comprehensive metrics calculation
  - Confusion matrix generation
  - Error analysis
  - Performance visualization
- **Technologies**: scikit-learn, matplotlib

#### main.py
- **Purpose**: Application entry point
- **Key Features**:
  - Command-line interface
  - Configuration management
  - Pipeline orchestration
- **Technologies**: argparse, logging

### Data and Configuration

#### requirements.txt
- Lists all project dependencies with specific versions
- Includes core ML libraries and utility packages

#### checkpoints/
- Directory for saved model states
- Contains:
  - Best model weights
  - Training checkpoints
  - Training history

## Required Library Versions

The project requires the following exact versions for compatibility:
```
pandas==2.2.3
numpy==2.2.5
scikit-learn==1.6.1
torch==2.7.0
transformers==4.51.3
tqdm==4.67.1
streamlit==1.45.0
nest_asyncio==1.6.0
textblob==0.19.0
```

## Setup and Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd fake-news-detection
```

2. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download the dataset:
   - Go to [Kaggle Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
   - Download both `Fake.csv` and `True.csv`
   - Place them in the `data/` directory

## Usage Guide

### 1. Data Processing and Preparation

The data processing pipeline consists of two main components:

#### Data Preparation (data_utils.py)
- Loads raw data from True.csv and Fake.csv
- Cleans text (removes URLs, special characters, etc.)
- Creates balanced train/val/test splits
- Saves processed data to CSV files

To process the data:
```bash
python data_utils.py
```

#### Dataset Verification (dataset.py)
- Loads pre-processed data splits
- Handles text tokenization using DistilBERT
- Provides PyTorch Dataset class for training
- Displays dataset statistics and class distribution

To verify the dataset:
```bash
python dataset.py
```

### 2. Model Training

The model uses DistilBERT with:
- Custom classification head
- Binary classification output (real/fake)
- Maximum text length of 512 tokens

#### Training Configuration

**Model Parameters**:
- Base Model: DistilBERT
- Maximum Sequence Length: 512 tokens
- Batch Size: 8
- Learning Rate: 2e-5
- Number of Epochs: 3
- Optimizer: AdamW
- Loss Function: CrossEntropyLoss

**Training Features**:
- Automatic mixed precision training
- Gradient accumulation
- Learning rate scheduling
- Early stopping with patience of 3
- Model checkpointing every 2 epochs
- Validation after each epoch
- F1 score-based model selection

To train the model:
```bash
python train.py
```

For testing with a smaller dataset:
```bash
python train.py --test
```

The training script:
- Saves best model based on validation F1 score
- Creates checkpoints every 2 epochs
- Tracks training metrics

### 3. Model Checkpoints

Checkpoints are saved in the `checkpoints/` directory:
- `best_model.pt`: Best model based on validation F1 score
- `checkpoint_epoch_X.pt`: Checkpoints every 2 epochs
- `training_history.pt`: Training metrics history

### 4. Web Interface (Streamlit)

An optional Streamlit-based UI is included to test articles in real time.

To launch the app:
```bash
streamlit run app.py
```

The web interface provides:
- Real-time article analysis
- Confidence scores for predictions
- Emotion analysis of the text
- User-friendly input form
- Historical prediction tracking

### 5. Explainability & Emotion Features

This project includes advanced interpretability tools and emotional analysis:

**LIME Explanation**: Shows which words influenced the model's prediction most. Green = Real cues, Red = Fake cues.

**Emotion Analysis**: Uses a pre-trained DistilRoBERTa model to extract emotions like joy, fear, sadness, and anger from the article.

**Sentiment Analysis**: Calculates the overall sentiment polarity (Positive, Negative, or Neutral) using TextBlob.

**Psychological Cues Detection**: Highlights manipulative linguistic patterns, including:
- Personal pronouns (e.g., I, we, you)
- Certainty words (e.g., must, will, always)
- Negations (e.g., not, never, don't)
- Clickbait phrases (e.g., you won't believe, shocking, must read)

These features are accessible through the Streamlit interface and appear alongside predictions to enhance explainability.

### 6. Dataset Statistics

After processing:
- Total articles: 44,898
- Real news: 21,417
- Fake news: 23,481

Split sizes:
- Training set: 28,734 articles
- Validation set: 7,184 articles
- Test set: 8,980 articles

Class distribution is balanced across all splits (~52% fake, ~48% real).

## Hardware Requirements

- Minimum 8GB RAM
- 10GB free disk space
- CPU with 4+ cores recommended
- GPU not required but recommended for faster training

## Troubleshooting

Common issues and solutions:

1. **Memory Error during data processing**:
   - Reduce batch size in `data_utils.py`
   - Process data in smaller chunks

2. **CUDA out of memory**:
   - Reduce batch size in `train.py`
   - Use CPU if GPU memory is insufficient

3. **Dataset not found**:
   - Ensure `Fake.csv` and `True.csv` are in the `data/` directory
   - Check file permissions

4. **Dependencies conflict**:
   - Use the exact versions specified in `requirements.txt`
   - Create a fresh virtual environment

## Conclusion

This Fake News Detection System demonstrates a comprehensive approach to identifying potentially misleading news articles through multiple analytical layers:

### 1. Core Classification Performance
- Utilizes DistilBERT, a lightweight but powerful transformer model
- Achieves high accuracy in distinguishing between real and fake news
- Provides confidence scores for predictions
- Includes explainable AI features through LIME explanations

### 2. Multi-dimensional Analysis
The system goes beyond simple classification by incorporating:
- **Emotional Analysis**: Detects emotional undertones in articles using DistilRoBERTa
- **Psychological Cues**: Identifies manipulative language patterns
- **Sentiment Analysis**: Evaluates overall tone and polarity
- **Pattern Recognition**: Highlights potential clickbait and certainty markers

### 3. Practical Applications
- Real-time article analysis through a user-friendly web interface
- Batch processing capabilities for multiple articles
- Detailed reports with confidence scores and explanations
- Educational value in understanding fake news characteristics

### 4. Technical Achievements
- Efficient implementation using PyTorch and transformers
- Cross-platform compatibility (CPU, GPU, MPS)
- Scalable architecture for future enhancements
- Comprehensive documentation and error handling

### 5. Future Directions
Potential areas for improvement and expansion:
- Integration with real-time news APIs
- Enhanced multi-language support
- More sophisticated psychological analysis
- Improved handling of multimedia content
- Real-time fact-checking integration

This project serves as a foundation for developing more advanced fake news detection systems while providing valuable insights into the characteristics of misleading news content.
