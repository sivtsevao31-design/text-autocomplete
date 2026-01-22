# src/lstm_train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import sys
import json
import random

sys.path.append('.')

from src.lstm_model import LSTMLanguageModel
from src.next_token_dataset import NextTokenDataset
from src.eval_lstm import evaluate_rouge_lstm, print_rouge_results

def generate_examples(model, tokenizer, device, num_examples=5):
    """Генерирует примеры автодополнений"""
    print("\n" + "="*60)
    print("🔄 Примеры автодополнений модели")
    print("="*60)
    
    model.eval()
    
    # Примеры стартовых последовательностей
    start_sequences = [
        ["i", "love", "machine"],
        ["the", "weather", "is"],
        ["deep", "learning", "is"],
        ["today", "i", "went"],
        ["this", "is", "a"]
    ]
    
    # Конвертируем слова в индексы
    examples = []
    for words in start_sequences:
        indices = []
        for word in words:
            idx = tokenizer.word2idx.get(word, tokenizer.word2idx['<UNK>'])
            if idx != tokenizer.word2idx['<UNK>']:
                indices.append(idx)
        
        if len(indices) >= 2:  # Минимум 2 слова
            examples.append(indices)
    
    if not examples:
        # Используем случайные токены если слова не найдены
        valid_indices = [i for i in range(100) if tokenizer.idx2word.get(i) not in ['<PAD>', '<UNK>']]
        examples = [random.sample(valid_indices, 3) for _ in range(num_examples)]
    
    # Генерируем
    with torch.no_grad():
        for i, start_tokens in enumerate(examples[:num_examples]):
            # Конвертируем в текст
            start_text = ' '.join([tokenizer.idx2word[idx] for idx in start_tokens])
            
            # Генерируем продолжение
            generated = model.generate(
                start_tokens=start_tokens,
                max_length=20,
                temperature=0.8,
                top_k=50
            )
            
            # Конвертируем обратно в текст
            generated_text = ' '.join([
                tokenizer.idx2word.get(idx, '<UNK>') 
                for idx in generated[:len(start_tokens) + 10]  # Берем первые 10 сгенерированных
            ])
            
            print(f"\nПример {i+1}:")
            print(f"  Начало:    {start_text}")
            print(f"  Продолжение: {generated_text}")
    
    print("="*60)

def train_epoch(model, dataloader, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch} Training")
    
    for batch_idx, (x, y) in enumerate(progress_bar):
        x, y = x.to(device), y.to(device)  # x: [256, 30], y: [256]
        
        optimizer.zero_grad()
        
        # Forward pass
        logits, _ = model(x)  # [256, 30, 10000]
        
        # Берем последнее предсказание для следующего токена
        last_logits = logits[:, -1, :]  # [256, 10000]
        
        # Loss
        loss = criterion(last_logits, y)  # y: [256]
        
        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        
        if batch_idx % 50 == 0:
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg': f'{total_loss/(batch_idx+1):.4f}'
            })
    
    return total_loss / len(dataloader)

def evaluate_model(model, dataloader, criterion, device, tokenizer):
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for x, y in tqdm(dataloader, desc="Validation"):
            x, y = x.to(device), y.to(device)
            
            logits, _ = model(x)
            last_logits = logits[:, -1, :]
            
            loss = criterion(last_logits, y)
            total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    
    # ROUGE evaluation
    try:
        rouge_results, _, _ = evaluate_rouge_lstm(
            model=model,
            dataloader=dataloader,
            tokenizer=tokenizer,
            device=device,
            context_ratio=0.75
        )
    except Exception as e:
        print(f"⚠ ROUGE evaluation failed: {e}")
        rouge_results = {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
    
    return avg_loss, rouge_results

def train_model(config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Create directories
    os.makedirs('models/lstm', exist_ok=True)
    
    # Load data
    print("Loading datasets...")
    train_dataset = NextTokenDataset(
        csv_path='data/train.csv',
        vocab_size=config['vocab_size'],
        seq_length=config['seq_length']
    )
    
    val_dataset = NextTokenDataset(
        csv_path='data/val.csv',
        vocab_size=config['vocab_size'],
        seq_length=config['seq_length']
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False
    )
    
    # Create model
    print("Creating model...")
    model = LSTMLanguageModel(
        vocab_size=config['vocab_size'],
        embedding_dim=config['embedding_dim'],
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        dropout=config['dropout']
    ).to(device)
    
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    
    # Tokenizer
    class TokenizerWrapper:
        def __init__(self, dataset):
            self.idx2word = dataset.idx2word
            self.word2idx = dataset.word2idx
    
    tokenizer = TokenizerWrapper(val_dataset)
    
    # Training
    print("\n" + "="*60)
    print("Starting Training")
    print("="*60)
    
    best_val_loss = float('inf')
    
    for epoch in range(config['num_epochs']):
        print(f"\n{'='*40} Epoch {epoch+1}/{config['num_epochs']} {'='*40}")
        
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch+1)
        print(f"Train Loss: {train_loss:.4f}")
        
        # Validate
        val_loss, rouge_results = evaluate_model(
            model, val_loader, criterion, device, tokenizer
        )
        print(f"Val Loss:   {val_loss:.4f}")
        
        # Print ROUGE
        print_rouge_results(rouge_results)
        
        # Generate examples after each epoch
        generate_examples(model, tokenizer, device)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'train_loss': train_loss,
                'config': config
            }, 'models/lstm/best_model.pt')
            print(f"✅ Saved best model (val_loss: {val_loss:.4f})")
        
        # Save checkpoint
        if (epoch + 1) % config['save_every'] == 0:
            torch.save(model.state_dict(), f'models/lstm/epoch_{epoch+1}.pt')
            print(f"✅ Checkpoint saved")
    
    # Final examples
    print("\n" + "="*60)
    print("🏁 ФИНАЛЬНЫЕ ПРИМЕРЫ АВТОДОПОЛНЕНИЙ")
    print("="*60)
    generate_examples(model, tokenizer, device, num_examples=10)
    
    # Save final model
    torch.save(model.state_dict(), 'models/lstm/final_model.pt')
    
    print("\n" + "="*60)
    print("Training Complete!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Models saved in: models/lstm/")
    print("="*60)

# Оптимальная конфигурация
config = {
    'vocab_size': 10000,
    'seq_length': 30,
    'batch_size': 256,           # Большой батч для скорости
    'embedding_dim': 128,        # Уменьшенная размерность
    'hidden_dim': 256,           # Уменьшенная размерность
    'num_layers': 2,
    'dropout': 0.2,
    'learning_rate': 0.001,
    'num_epochs': 5,             # 5 эпох достаточно для начала
    'save_every': 1
}

if __name__ == "__main__":
    print("🚀 LSTM Language Model Training with Examples")
    print("="*60)
    
    print("Конфигурация:")
    for key, value in config.items():
        print(f"  {key:20}: {value}")
    
    print(f"\nОриентировочное время: ~{len(range(config['num_epochs'])) * 2} минут")
    print("="*60)
    
    train_model(config)