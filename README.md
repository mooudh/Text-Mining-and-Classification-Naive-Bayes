# Text Mining and Classification of GitHub README Files

## Project Overview

This project implements a text classification system to predict the release status of GitHub repositories based on their README files. Using Natural Language Processing (NLP) techniques and machine learning, the system analyzes README content to classify repositories as either "released" (True) or "not released" (False).

## Project Goals

The primary objective is to determine whether a GitHub repository has been released based solely on the textual content of its README file, using text mining and classification techniques.

## Dataset

- **Source**: GitHub repositories with README files
- **Columns**:
  - `owner`: Repository owner
  - `repo`: Repository name
  - `release`: Boolean indicating release status (True/False)
  - `stars`: Number of stars
  - `language`: Programming language
  - `readme`: README file content (text)

- **Dataset Size**: 4,659 repositories (after deduplication)
- **Class Distribution**: 
  - Released (True): 50.47%
  - Not Released (False): 49.53%
  - The dataset is nearly balanced, which is ideal for binary classification

## Methodology

### 1. Data Preprocessing

#### Duplicate Removal
- Removed duplicate entries based on `owner` and `repo` columns
- Kept the first occurrence of duplicates

#### Text Cleaning
The README text underwent comprehensive cleaning:
- **Markdown Headers**: Removed `#` characters used for markdown headers
- **HTML Tags**: Removed all HTML code using regex pattern matching
- **Images**: Removed markdown image syntax `![alt](url)`
- **Code Blocks**: Replaced code blocks (```...```) with `[code]` placeholder
- **Newline Standardization**: Normalized various newline characters (`\r\n`, `\r`, `\n`)

#### Missing Value Handling
- Replaced null values with empty strings
- Ensured all readme values are of string type

### 2. Feature Engineering

#### TF-IDF Vectorization
- **Vectorizer**: `TfidfVectorizer` from scikit-learn
- **Parameters**:
  - `min_df=5`: Minimum document frequency (word must appear in at least 5 documents)
  - `ngram_range=(1,2)`: Uses both unigrams (single words) and bigrams (word pairs)
- **Purpose**: Converts raw text into numerical features that capture word importance

### 3. Model Selection

#### Multinomial Naive Bayes Classifier
- **Algorithm**: `MultinomialNB` from scikit-learn
- **Rationale**: 
  - Well-suited for text classification tasks
  - Efficient with high-dimensional sparse data (like TF-IDF vectors)
  - Works well with discrete features (word counts/frequencies)
  - Fast training and prediction

### 4. Model Training & Evaluation

#### Train-Test Split
- **Test Size**: 33% of the dataset
- **Random State**: 42 (for reproducibility)
- **Split Variables**:
  - Features (X): Preprocessed README text
  - Labels (y): Binary release status (True/False, converted to 1/0)

#### Evaluation Metrics
The model performance is assessed using:
- **Precision**: Ratio of correctly predicted positives to total predicted positives
- **Recall**: Ratio of correctly predicted positives to total actual positives
- **F1-Score**: Harmonic mean of precision and recall
- **Accuracy**: Overall proportion of correctly classified instances
- **Support**: Number of actual occurrences of each class in the test set

## Results

### Model Performance Summary

**Overall Accuracy**: 60.00%

**Class-Specific Metrics**:

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| False (Not Released) | 0.50000 | 0.71429 | 0.58824 | 28 |
| True (Released) | 0.73333 | 0.52381 | 0.61111 | 42 |
| **Macro Avg** | 0.61667 | 0.61905 | 0.59967 | - |
| **Weighted Avg** | 0.64000 | 0.60000 | 0.60196 | - |

### Performance Interpretation

#### Released Class (True)
- **Precision (73.33%)**: When the model predicts "released", it's correct about 73% of the time
- **Recall (52.38%)**: The model identifies about 52% of all actually released repositories
- **F1-Score (61.11%)**: Balanced measure indicating moderate performance

#### Not Released Class (False)
- **Precision (50.00%)**: Moderate precision for non-released repositories
- **Recall (71.43%)**: Higher recall, meaning the model catches most non-released repositories
- **F1-Score (58.82%)**: Moderate performance

### Key Insights

1. **Better Precision for Released Repos**: The model has higher confidence when predicting released repositories (73% precision)
2. **Lower Recall for Released Repos**: The model misses approximately 48% of released repositories
3. **Balanced Dataset**: The nearly equal class distribution (50.47% vs 49.53%) helps prevent class imbalance issues
4. **Room for Improvement**: 60% accuracy suggests potential for enhancement through feature engineering or alternative models

### Feature Analysis

The project includes analysis of the top 50 features (words or n-grams) that are most indicative of released repositories. These features are identified using:
- **Feature Log Probabilities**: Extracted from the trained MultinomialNB classifier
- **Top Features Selection**: Features with highest log probabilities for the "released" class

This analysis helps understand which words or terms in README files are most predictive of a repository's release status.

## Dependencies

```python
pandas          # Data manipulation and analysis
numpy           # Numerical computing
gensim          # Word2Vec models (imported but not used in main workflow)
scikit-learn    # Machine learning library
    - TfidfVectorizer      # Text vectorization
    - MultinomialNB        # Naive Bayes classifier
    - train_test_split     # Data splitting
    - classification_report # Evaluation metrics
    - KFold, cross_val_score # Cross-validation (imported but not used)
```

## File Structure

```
Text Mining-classification/
├── TextMiningElnaz.ipynb    # Main Jupyter notebook with complete workflow
├── dataset.csv              # GitHub repository dataset (required for execution)
├── requirements.txt         # Python package dependencies
└── README.md                 # This file
```

## Usage Instructions

1. **Prepare the Dataset**:
   - Ensure `dataset.csv` is in the same directory as the notebook
   - The CSV should contain columns: `owner`, `repo`, `release`, `stars`, `language`, `readme`

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   
   Or install individually:
   ```bash
   pip install pandas numpy scikit-learn gensim
   ```

3. **Run the Notebook**:
   - Open `TextMiningElnaz.ipynb` in Jupyter Notebook or JupyterLab
   - Execute cells sequentially
   - The notebook is divided into logical sections:
     - Data loading and preprocessing
     - Binary classification setup
     - Model training and evaluation
     - Performance analysis
     - Feature extraction

4. **Interpret Results**:
   - Review the classification report for detailed metrics
   - Examine the top features to understand predictive patterns

## Future Improvements

1. **Enhanced Text Preprocessing**:
   - Implement more sophisticated tokenization
   - Add stemming or lemmatization
   - Handle emojis and special characters better
   - Preserve important markdown structure

2. **Feature Engineering**:
   - Experiment with different n-gram ranges
   - Try character-level n-grams
   - Incorporate metadata features (stars, language)
   - Use word embeddings (Word2Vec, GloVe) as an alternative to TF-IDF

3. **Model Optimization**:
   - Hyperparameter tuning for MultinomialNB (alpha smoothing parameter)
   - Try alternative classifiers:
     - Logistic Regression
     - Support Vector Machines (SVM)
     - Random Forest
     - Gradient Boosting (XGBoost, LightGBM)
   - Implement ensemble methods

4. **Evaluation Enhancements**:
   - Add cross-validation for more robust evaluation
   - Generate confusion matrix for visual analysis
   - Implement ROC curve and AUC score
   - Use stratified sampling for train-test split

5. **Additional Analysis**:
   - Visualize top features with word clouds
   - Analyze misclassified examples
   - Feature importance visualization
   - Text length analysis and its impact on classification

## Limitations

1. **Model Accuracy**: Current accuracy of 60% is moderate and may not be suitable for production use
2. **Limited Context**: Only uses README text; doesn't consider other repository metadata
3. **Language Bias**: May be biased toward repositories with certain languages or documentation styles
4. **Temporal Factors**: Doesn't account for when the repository was created or last updated
5. **Definition of "Release"**: The binary classification may oversimplify the concept of a "released" repository

## License

This project is for educational and research purposes.

---

**Note**: This README provides a comprehensive overview of the text mining and classification project. For detailed code execution and intermediate results, please refer to the Jupyter notebook file.

