import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'[^\w\s.,!?]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize_text(text):
    # Простая токенизация: разбиваем по пробелам и знакам препинания
    tokens = re.findall(r'\b\w+\b|[.,!?]', text)
    return tokens

def process_and_split(input_path, train_path, val_path, test_path):
    # Читаем текстовый файл
    with open(input_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
    
    df = pd.DataFrame(lines, columns=['text'])
    df['cleaned_text'] = df['text'].apply(clean_text)
    df['tokens'] = df['cleaned_text'].apply(tokenize_text)
    
    # Разделяем: 70% train, 15% val, 15% test
    train_val, test = train_test_split(df, test_size=0.15, random_state=42)
    train, val = train_test_split(train_val, test_size=0.176, random_state=42)
    
    # Сохраняем
    train[['cleaned_text', 'tokens']].to_csv(train_path, index=False)
    val[['cleaned_text', 'tokens']].to_csv(val_path, index=False)
    test[['cleaned_text', 'tokens']].to_csv(test_path, index=False)
    
    print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    print(f"Сохранено: {train_path}, {val_path}, {test_path}")

if __name__ == "__main__":
    process_and_split(
        input_path='data/tweets.txt',
        train_path='data/train.csv',
        val_path='data/val.csv',
        test_path='data/test.csv'
    )