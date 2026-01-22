import torch
import evaluate
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd
import sys
import os

# Добавляем путь для импорта
sys.path.append('.')

# Импортируем твои модули
try:
    from src.lstm_model import LSTMLanguageModel
    from src.next_token_dataset import NextTokenDataset
    print("✅ Модель и датасет импортированы")
except ImportError as e:
    print(f"❌ Ошибка импорта: {e}")
    print("Убедись что файлы lstm_model.py и next_token_dataset.py в папке src/")
    sys.exit(1)

def tokens_to_text(token_ids, tokenizer):
    """Конвертирует индексы токенов в текст"""
    words = []
    
    # Если это тензор, конвертируем в список
    if isinstance(token_ids, torch.Tensor):
        token_ids = token_ids.tolist()
    
    # Обрабатываем каждый индекс
    for idx in token_ids:
        # Если вложенный список
        if isinstance(idx, list):
            if idx:
                idx = idx[0]
            else:
                continue
        
        # Конвертируем в int
        try:
            idx_int = int(idx)
        except (ValueError, TypeError):
            continue
        
        # Пропускаем PAD токены (0)
        if idx_int == 0:
            continue
        
        # Получаем слово из словаря
        word = tokenizer.idx2word.get(idx_int, '<UNK>')
        
        # Пропускаем служебные токены
        if word not in ['<PAD>', '<UNK>']:
            words.append(word)
    
    return ' '.join(words)

def evaluate_rouge_lstm(model, dataloader, tokenizer, device='cpu', context_ratio=0.75):
    """
    Оценка модели LSTM с помощью метрики ROUGE
    
    Args:
        model: LSTM модель с методом generate()
        dataloader: DataLoader с данными (x, y) из NextTokenDataset
        tokenizer: объект с idx2word для конвертации индексов в слова
        device: cpu или cuda
        context_ratio: какая часть текста даётся как контекст
    """
    # Загружаем метрику ROUGE
    rouge = evaluate.load('rouge')
    
    # Переводим модель в режим оценки
    model.eval()
    model.to(device)
    
    all_predictions = []
    all_references = []
    
    print(f"\n🔍 Оценка ROUGE (context: {context_ratio*100}%)")
    
    with torch.no_grad():
        for batch_idx, (x_batch, y_batch) in enumerate(tqdm(dataloader, desc="ROUGE Evaluation")):
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            
            for i in range(x_batch.size(0)):
                # Получаем полную последовательность
                full_seq = x_batch[i].tolist()  # [seq_len]
                target_seq = y_batch[i].tolist()  # [seq_len]
                
                # Определяем длину контекста
                seq_len = len(full_seq)
                context_len = int(seq_len * context_ratio)
                
                if context_len < 1:
                    continue
                
                # Контекст для генерации (первые context_len токенов)
                context = full_seq[:context_len]
                
                # Целевая часть (оставшиеся токены)
                reference_tokens = full_seq[context_len:]
                
                # Генерируем продолжение
                try:
                    generated_tokens = model.generate(
                        context,
                        max_length=seq_len - context_len,
                        temperature=0.8,
                        top_k=50
                    )
                    
                    # Берем только сгенерированную часть
                    if len(generated_tokens) > len(context):
                        generated_tokens = generated_tokens[len(context):len(context) + len(reference_tokens)]
                    
                    # Конвертируем в текст
                    pred_text = tokens_to_text(generated_tokens, tokenizer)
                    ref_text = tokens_to_text(reference_tokens, tokenizer)
                    
                    # Пропускаем пустые
                    if pred_text.strip() and ref_text.strip():
                        all_predictions.append(pred_text)
                        all_references.append(ref_text)
                        
                except Exception as e:
                    print(f"⚠ Ошибка генерации: {e}")
                    continue
            
            # Ограничиваем для быстрой оценки
            if len(all_predictions) >= 100:
                break
    
    # Вычисляем ROUGE метрики
    if all_predictions:
        results = rouge.compute(
            predictions=all_predictions,
            references=all_references,
            use_stemmer=True,
            use_aggregator=True
        )
    else:
        results = {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
        print("⚠ Нет данных для оценки")
    
    return results, all_predictions, all_references

def print_rouge_results(results):
    """Красиво выводит результаты ROUGE"""
    print("\n" + "="*60)
    print("📊 ROUGE METRICS (evaluate library)")
    print("="*60)
    
    for metric_name in ['rouge1', 'rouge2', 'rougeL']:
        if metric_name in results:
            score = results[metric_name]
            if hasattr(score, 'mid'):  # DetailedScore object
                print(f"\n{metric_name.upper():<10}")
                print(f"  F1:       {score.mid.fmeasure:.4f}")
                print(f"  Precision:{score.mid.precision:.4f}")
                print(f"  Recall:   {score.mid.recall:.4f}")
            else:  # Просто число
                print(f"{metric_name.upper():<10}: {score:.4f}")
    
    print("="*60)

# ========== ОСНОВНОЙ ЗАПУСК ==========
if __name__ == "__main__":
    print("🚀 Запуск ROUGE оценки для LSTM модели")
    print("="*60)
    
    # Конфигурация
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    VOCAB_SIZE = 10000
    SEQ_LENGTH = 30
    BATCH_SIZE = 32
    NUM_SAMPLES = 100
    MODEL_PATH = 'models/lstm/best_model.pt'  # путь к обученной модели
    TEST_DATA_PATH = 'data/test.csv'
    
    print(f"Устройство: {DEVICE}")
    print(f"Vocab size: {VOCAB_SIZE}")
    print(f"Seq length: {SEQ_LENGTH}")
    
    # 1. Загружаем модель
    print("\n1. Загрузка модели LSTM...")
    model = LSTMLanguageModel(
        vocab_size=VOCAB_SIZE,
        embedding_dim=256,
        hidden_dim=512,
        num_layers=2,
        dropout=0.3
    ).to(DEVICE)
    
    # Пробуем загрузить обученные веса
    if os.path.exists(MODEL_PATH):
        try:
            model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
            print(f"✅ Веса загружены: {MODEL_PATH}")
        except Exception as e:
            print(f"⚠ Не удалось загрузить веса: {e}")
            print("Используются случайные веса")
    else:
        print(f"⚠ Файл модели не найден: {MODEL_PATH}")
        print("Запустите обучение: python src/lstm_train.py")
    
    # 2. Загружаем тестовые данные
    print("\n2. Загрузка тестового датасета...")
    if not os.path.exists(TEST_DATA_PATH):
        print(f"❌ Файл не найден: {TEST_DATA_PATH}")
        print("Создайте test.csv через data_utils.py")
        sys.exit(1)
    
    test_dataset = NextTokenDataset(
        TEST_DATA_PATH, 
        vocab_size=VOCAB_SIZE, 
        seq_length=SEQ_LENGTH
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False
    )
    print(f"✅ Загружено: {len(test_dataset)} примеров")
    
    # 3. Создаем токенизатор из датасета
    class TokenizerWrapper:
        def __init__(self, dataset):
            self.idx2word = dataset.idx2word
            self.word2idx = dataset.word2idx
    
    tokenizer = TokenizerWrapper(test_dataset)
    print(f"✅ Токенизатор: {len(tokenizer.idx2word)} токенов")
    
    # 4. Выполняем оценку
    print("\n3. Вычисление метрик ROUGE...")
    try:
        results, predictions, references = evaluate_rouge_lstm(
            model=model,
            dataloader=test_loader,
            tokenizer=tokenizer,
            device=DEVICE,
            context_ratio=0.75  # 75% контекст, 25% генерация
        )
        
        # 5. Выводим результаты
        print_rouge_results(results)
        
        # 6. Показываем примеры
        if predictions:
            print("\n📝 Примеры:")
            print("-" * 50)
            for i in range(min(3, len(predictions))):
                print(f"\nПример {i+1}:")
                print(f"Эталон:  {references[i][:80]}...")
                print(f"Модель:  {predictions[i][:80]}...")
                print("-" * 30)
        
        # 7. Сохраняем результаты
        os.makedirs('models/lstm', exist_ok=True)
        results_df = pd.DataFrame({
            'reference': references,
            'prediction': predictions
        })
        results_df.to_csv('models/lstm/rouge_results.csv', index=False)
        print(f"\n💾 Результаты сохранены: models/lstm/rouge_results.csv")
        
    except Exception as e:
        print(f"\n❌ Ошибка оценки: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)
    print("✅ Оценка завершена")
    print("="*60)