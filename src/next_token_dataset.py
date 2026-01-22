import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import ast
from collections import Counter

class NextTokenDataset(Dataset):
    """Dataset для задачи предсказания следующего токена."""
    
    def __init__(self, csv_path, vocab_size=10000, seq_length=50):
        """
        Args:
            csv_path: путь к CSV файлу с колонками ['cleaned_text', 'tokens']
            vocab_size: размер словаря
            seq_length: длина последовательности
        """
        # Загрузка данных
        self.df = pd.read_csv(csv_path)
        
        # Конвертируем строки с токенами в списки
        if isinstance(self.df['tokens'].iloc[0], str):
            self.df['tokens'] = self.df['tokens'].apply(ast.literal_eval)
        
        # Собираем все токены
        self.all_tokens = self.df['tokens'].tolist()
        
        # Строим словарь
        self.word2idx, self.idx2word = self._build_vocab(vocab_size)
        
        # Параметры
        self.seq_length = seq_length
        self.vocab_size = vocab_size
        
        # Подготавливаем последовательности
        self.sequences, self.next_tokens = self._prepare_sequences()
    
    def _build_vocab(self, vocab_size):
        """Строит словарь из всех токенов."""
        counter = Counter()
        
        # Считаем частоту токенов
        for tokens in self.all_tokens:
            counter.update(tokens)
        
        # Берем N самых частых токенов
        most_common = counter.most_common(vocab_size - 2)  # -2 для PAD и UNK
        vocab_words = ['<PAD>', '<UNK>'] + [word for word, _ in most_common]
        
        # Создаем mappings
        word2idx = {word: idx for idx, word in enumerate(vocab_words)}
        idx2word = {idx: word for word, idx in word2idx.items()}
        
        print(f"Vocabulary built: {len(word2idx)} tokens")
        return word2idx, idx2word
    
    def _prepare_sequences(self):
        """
        Создает последовательности для обучения.
        Каждая последовательность длины seq_length и следующий токен.
        """
        sequences = []
        next_tokens = []
        
        for tokens in self.all_tokens:
            # Конвертируем слова в индексы
            indices = [self.word2idx.get(token, self.word2idx['<UNK>']) 
                      for token in tokens]
            
            # Создаем sliding window
            for i in range(len(indices) - self.seq_length):
                seq = indices[i:i + self.seq_length]
                next_token = indices[i + self.seq_length]
                
                sequences.append(seq)
                next_tokens.append(next_token)
        
        print(f"Prepared {len(sequences)} sequences")
        return torch.tensor(sequences), torch.tensor(next_tokens)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.next_tokens[idx]
    
    def get_vocab_size(self):
        return self.vocab_size
    
    def decode_tokens(self, token_ids):
        """Конвертирует индексы обратно в слова."""
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        
        words = []
        for idx in token_ids:
            word = self.idx2word.get(int(idx), '<UNK>')
            if word not in ['<PAD>', '<UNK>']:
                words.append(word)
        return words


# Тестирование
if __name__ == "__main__":
    print("Testing NextTokenDataset...")
    
    # Проверяем существование тестового файла
    import os
    test_path = 'data/test.csv'
    
    if not os.path.exists(test_path):
        print(f"Creating test data at {test_path}")
        os.makedirs('data', exist_ok=True)
        test_data = {
            'cleaned_text': [
                'this is a test sentence for the dataset',
                'machine learning is interesting and fun'
            ],
            'tokens': [
                ['this', 'is', 'a', 'test', 'sentence', 'for', 'the', 'dataset'],
                ['machine', 'learning', 'is', 'interesting', 'and', 'fun']
            ]
        }
        pd.DataFrame(test_data).to_csv(test_path, index=False)
    
    # Создаем датасет
    dataset = NextTokenDataset(
        csv_path=test_path,
        vocab_size=1000,
        seq_length=3
    )
    
    print(f"\nDataset info:")
    print(f"  Size: {len(dataset)} samples")
    print(f"  Vocabulary: {len(dataset.idx2word)} tokens")
    print(f"  Sequence length: {dataset.seq_length}")
    
    # Проверяем первый элемент
    if len(dataset) > 0:
        x, y = dataset[0]
        print(f"\nFirst sample:")
        print(f"  Input sequence: {x.tolist()}")
        print(f"  Next token: {y.item()}")
        print(f"  Decoded input: {dataset.decode_tokens(x)}")
        print(f"  Decoded target: {dataset.idx2word.get(y.item(), '<UNK>')}")
    
    print("\n✅ NextTokenDataset ready to use!")