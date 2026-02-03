import pandas as pd
import numpy as np
import re
import requests
import io
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split

# ==========================================
# 1. SETUP & UTILITIES
# ==========================================

def download_dataset():
    """
    Downloads the UpdatedResumeDataSet.csv from a public GitHub mirror.
    Returns a pandas DataFrame.
    """
    file_path = "UpdatedResumeDataSet.csv"
    
    # Check if file already exists locally
    try:
        import os
        if os.path.exists(file_path):
            print(f"Found local dataset: {file_path}")
            return pd.read_csv(file_path)
    except Exception as e:
        print(f"Error reading local file: {e}")

    url = "https://raw.githubusercontent.com/611noorsaeed/Resume-Screening-App/main/UpdatedResumeDataSet.csv"
    print(f"Downloading dataset from {url}...")
    try:
        response = requests.get(url)
        response.raise_for_status()  # Check for HTTP errors
        # Load the CSV content into a pandas DataFrame
        df = pd.read_csv(io.StringIO(response.text))
        print("Dataset downloaded successfully.")
        
        # Save to local for future runs
        df.to_csv(file_path, index=False)
        return df
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return None

def initialize_nltk():
    """
    Ensures that necessary NLTK resources are available.
    Downloads them if not present.
    """
    resources = ['stopwords', 'wordnet', 'omw-1.4']
    for res in resources:
        try:
            nltk.data.find(f'corpora/{res}')
        except LookupError:
            print(f"Downloading NLTK resource: {res}")
            nltk.download(res, quiet=True)

# Initialize NLP resources
initialize_nltk()
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# ==========================================
# 2. PREPROCESSING
# ==========================================

def preprocess_text(text):
    """
    Cleans and preprocesses the Resume/Job Description text.
    Steps:
    1. Lowercasing
    2. Removing special characters and URLs
    3. Tokenization (splitting by whitespace)
    4. Removing stopwords
    5. Lemmatization (reducing words to base form)
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Lowercasing
    text = text.lower()
    
    # 2. textual cleaning (remove URLs, special chars, punctuation)
    # Remove URLs
    text = re.sub(r'http\S+\s*', ' ', text)
    # Remove RT and cc
    text = re.sub(r'RT|cc', ' ', text)
    # Remove hashtags and mentions
    text = re.sub(r'#\S+|@\S+', ' ', text)
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # 3. Tokenization & 4. Stopword Removal & 5. Lemmatization
    # Split text into words
    words = text.split()
    
    # Filter out stopwords and apply lemmatization
    # We use a list comprehension for efficiency ("Pythonic" way)
    filtered_words = []
    for word in words:
        if word not in stop_words and len(word) > 2: # distinct words > 2 chars
            try:
                lemma = lemmatizer.lemmatize(word)
                filtered_words.append(lemma)
            except Exception:
                # If NLTK resource (wordnet) is missing, just use the original word
                filtered_words.append(word)
    
    # Join back into a single string
    return " ".join(filtered_words)

# ==========================================
# 3. MAIN APPLICATION LOGIC
# ==========================================

def main():
    # --- Step 1: Input Job Description ---
    print("\n" + "="*50)
    print("PASTE THE JOB DESCRIPTION BELOW")
    print("Type 'DONE' (in all caps) on a new line when you are finished.")
    print("="*50 + "\n")
    
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
             break
        if line.strip() == 'DONE':
            break
        lines.append(line)
    
    job_description = "\n".join(lines)
    
    if len(job_description.strip()) < 10:
        print("\n[!] Job Description is too short or empty. Using default test JD.")
        job_description = """
        Data Scientist Job Description:
        We are looking for a Data Scientist with strong skills in Python, Machine Learning, and NLP.
        Experience with Scikit-Learn, Pandas, and NumPy is required.
        Deep learning knowledge (TensorFlow, PyTorch) is a plus but not mandatory.
        Must be able to clean data, visualize insights, and build predictive models.
        """

    print("\n--- JOB DESCRIPTION (Processing...) ---")
    print(job_description[:200] + "..." if len(job_description) > 200 else job_description)

    # --- Step 1.5: Input Custom Resume (Optional) ---
    print("\n" + "="*50)
    print("PASTE YOUR CUSTOM RESUME (OPTIONAL)")
    print("Type 'DONE' (in all caps) on a new line when you are finished.")
    print("If you don't have one, just type 'DONE' immediately.")
    print("="*50 + "\n")
    
    resume_lines = []
    while True:
        try:
            r_line = input()
        except EOFError:
             break
        if r_line.strip() == 'DONE':
            break
        resume_lines.append(r_line)
    
    custom_resume_text = "\n".join(resume_lines)
    has_custom_resume = len(custom_resume_text.strip()) > 10

    if has_custom_resume:
        print("\n[+] Custom resume received.")
    else:
        print("\n[-] No custom resume provided. Proceeding with dataset evaluation only.")

    # --- Step 2: Load Resume Data ---
    df = download_dataset()
    if df is None:
        return

    # View first few rows to understand structure
    # The dataset usually has columns: 'Category', 'Resume'
    print(f"\nDataset loaded with {len(df)} resumes.")
    
    # --- Step 3: Preprocessing ---
    print("\nPreprocessing resumes... (Lowercasing, Cleaning, Lemmatizing)")
    # Apply the preprocessing function to the 'Resume' column
    df['Cleaned_Resume'] = df['Resume'].apply(preprocess_text)
    
    # Preprocess the Job Description & Custom Resume
    cleaned_jd = preprocess_text(job_description)
    if has_custom_resume:
        cleaned_custom_resume = preprocess_text(custom_resume_text)
    
    # --- Step 4: 80/20 Train-Test Split ---
    print("\nSplitting data 80% Training (Knowledge Base) / 20% Testing (Unseen Candidates)...")
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    print(f"Training Set: {len(train_df)} resumes")
    print(f"Testing Set:  {len(test_df)} resumes")

    # --- Step 5: Feature Extraction (TF-IDF) ---
    print("\nConverting text to TF-IDF vectors...")
    
    # Initialize TfidfVectorizer
    tfidf = TfidfVectorizer(max_features=2000)
    
    # IMPORTANT: Fit ONLY on Training Data + Job Description
    # We do NOT let the model see the Test Data or Custom Resume during 'learning'
    # This simulates the real world where we map new resumes to our existing "vocabulary"
    train_text = train_df['Cleaned_Resume'].tolist() + [cleaned_jd]
    tfidf.fit(train_text)
    
    # Transform datasets
    # 1. Job Description
    jd_vector = tfidf.transform([cleaned_jd])
    
    # 2. Test Data (The 20%)
    test_vectors = tfidf.transform(test_df['Cleaned_Resume'])
    
    # 3. Custom Resume (If exists)
    custom_vector = None
    if has_custom_resume:
        custom_vector = tfidf.transform([cleaned_custom_resume])
    
    # --- Step 6: Similarity Computation & Ranking (On TEST SET) ---
    print("\nComputing Cosine Similarity for Test Set & Custom Resume...")
    
    # Calculate cosine similarity between JD and Test resumes
    test_similarity_scores = cosine_similarity(test_vectors, jd_vector).flatten()
    
    # Add scores to the Test DataFrame (Use .copy() to avoid SettingWithCopyWarning)
    test_results = test_df.copy()
    test_results['Similarity_Score'] = test_similarity_scores
    
    # Sort Test Results
    ranked_test = test_results.sort_values(by='Similarity_Score', ascending=False).reset_index(drop=True)
    ranked_test['Rank'] = ranked_test.index + 1
    
    # Handle Custom Resume Ranking
    custom_rank_info = None
    if has_custom_resume:
        custom_score = cosine_similarity(custom_vector, jd_vector).flatten()[0]
        
        # Determine where it would fall in the ranked list
        # We can find the count of people with a higher score efficiently
        better_candidates = ranked_test[ranked_test['Similarity_Score'] > custom_score]
        custom_rank = len(better_candidates) + 1
        
        custom_rank_info = {
            'score': custom_score,
            'rank': custom_rank,
            'total': len(ranked_test) + 1 # +1 including the custom resume itself
        }

    # --- Step 7: Output Display ---
    print("\n" + "="*80)
    print("RESULTS (Evaluated on 20% Unseen Test Set)")
    print("="*80)
    
    if has_custom_resume:
        print(f"\n>>> YOUR CUSTOM RESUME REPORT <<<")
        print(f"Similarity Score: {custom_rank_info['score']:.4f}")
        print(f"Rank: #{custom_rank_info['rank']} out of {custom_rank_info['total']} candidates")
        
        # Provide some context
        if custom_rank_info['rank'] <= 5:
            print("Verdict: EXCELLENT MATCH! You are in the top 5.")
        elif custom_rank_info['rank'] <= 20:
             print("Verdict: GOOD MATCH. You are a strong contender.")
        else:
             print("Verdict: LOW MATCH. Your resume might need more relevant keywords.")
        print("-" * 80)

    print("\n--- TOP 10 RECOMMENDATIONS FROM DATASET (Testing Set) ---")
    
    # Helper to truncate text
    def shorten_text(text, length=100):
        return text[:length] + "..." if len(text) > length else text

    # Display loop
    print(f"{'Rank':<5} | {'Score':<8} | {'Category':<15} | {'Resume Snippet'}")
    print("-" * 80)
    
    for _, row in ranked_test.head(10).iterrows():
        rank = row['Rank']
        score = f"{row['Similarity_Score']:.4f}"
        category = row['Category']
        original_snippet = shorten_text(row['Resume'].replace('\n', ' '), 50)
        
        print(f"{rank:<5} | {score:<8} | {category:<15} | {original_snippet}")

if __name__ == "__main__":
    main()
