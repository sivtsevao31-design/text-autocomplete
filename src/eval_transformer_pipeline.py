# src/eval_transformer_pipeline.py
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel
import evaluate
from tqdm import tqdm
import sys
import os

# Добавляем путь для импорта
sys.path.append('.')

def load_dataset_texts(csv_path='data/val.csv', max_samples=500):
    """Загружает тексты из датасета"""
    import pandas as pd
    import ast
    
    print(f"Загрузка датасета из {csv_path}...")
    
    try:
        # Загружаем CSV
        df = pd.read_csv(csv_path)
        
        # Проверяем колонки
        if 'tokens' not in df.columns:
            raise ValueError("CSV должен содержать колонку 'tokens'")
        
        # Конвертируем токены из строки в список
        if isinstance(df['tokens'].iloc[0], str):
            df['tokens'] = df['tokens'].apply(ast.literal_eval)
        
        texts = []
        vocab = set()
        
        # Собираем тексты
        for tokens in df['tokens'].iloc[:max_samples]:
            # Фильтруем служебные токены
            filtered_tokens = []
            for token in tokens:
                if isinstance(token, str) and token not in ['<PAD>', '<UNK>']:
                    filtered_tokens.append(token)
                    vocab.add(token)
            
            if len(filtered_tokens) >= 3:  # Минимум 10 слов
                text = ' '.join(filtered_tokens)
                texts.append(text)
        
        print(f"✅ Загружено: {len(texts)} текстов")
        print(f"   Уникальных слов: {len(vocab)}")
        
        return texts
        
    except Exception as e:
        print(f" Ошибка загрузки датасета: {e}")
        print("Используем тестовые данные...")
        
        # Возвращаем тестовые данные
        return [
            "i love machine learning and artificial intelligence",
            "the weather is really nice today in the park",
            "today i went to the store to buy some groceries",
            "deep learning models can recognize patterns in data",
            "natural language processing is a field of ai"
        ]

def evaluate_distilgpt2_on_dataset():
    """Оценка DistilGPT2 на датасете"""
    print("🚀 Оценка DistilGPT2 Transformer на датасете")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # 1. Загружаем модель
    print("\n1. Загрузка DistilGPT2...")
    tokenizer = GPT2Tokenizer.from_pretrained('distilgpt2')
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained('distilgpt2').to(device)
    model.eval()
    
    print(f"✅ Модель загружена")
    print(f"   Параметров: {sum(p.numel() for p in model.parameters()):,}")
    
    # 2. Загружаем данные из датасета
    print("\n2. Загрузка датасета...")
    texts = load_dataset_texts('data/val.csv', max_samples=200)
    
    if not texts:
        print("❌ Не удалось загрузить данные")
        return
    
    # 3. Тестируем параметры генерации
    print("\n3. Тестирование параметров генерации...")
    test_text = texts[0][:50] + "..." if len(texts[0]) > 50 else texts[0]
    print(f"   Тестовый текст: '{test_text}'")
    
    param_configs = [
        {"name": "Low creativity", "temp": 0.3, "top_k": 20, "top_p": 0.9},
        {"name": "Balanced", "temp": 0.7, "top_k": 50, "top_p": 0.9},
        {"name": "High creativity", "temp": 1.0, "top_k": 100, "top_p": 0.95},
    ]
    
    for config in param_configs:
        inputs = tokenizer.encode(test_text, return_tensors='pt').to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_length=inputs.shape[1] + 30,
                temperature=config["temp"],
                top_k=config["top_k"],
                top_p=config["top_p"],
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                no_repeat_ngram_size=2
            )
        
        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"\n   {config['name']} (temp={config['temp']}, top_k={config['top_k']}):")
        print(f"   {generated[:100]}...")
    
    # 4. Оцениваем ROUGE с лучшими параметрами
    print("\n4. Вычисление ROUGE метрик с лучшими параметрами...")
    rouge = evaluate.load('rouge')
    predictions = []
    references = []
    
    context_ratio = 0.75  # 3/4 контекст, 1/4 генерация
    best_params = {"temp": 0.7, "top_k": 50, "top_p": 0.9}  # Лучшие параметры
    
    for i, text in enumerate(tqdm(texts[:100], desc="Evaluating ROUGE")):
        try:
            # Токенизируем
            inputs = tokenizer.encode(text, return_tensors='pt').to(device)
            tokens = inputs[0].tolist()
            
            # Пропускаем слишком короткие
            if len(tokens) < 20:
                continue
                
            # Разделяем на контекст (3/4) и цель (1/4)
            split_point = int(len(tokens) * context_ratio)
            if split_point < 10 or len(tokens) - split_point < 5:
                continue
                
            context = tokens[:split_point]
            target = tokens[split_point:]
            
            # Генерируем продолжение с лучшими параметрами
            with torch.no_grad():
                context_tensor = torch.tensor([context]).to(device)
                outputs = model.generate(
                    context_tensor,
                    max_length=len(context) + len(target) + 5,
                    temperature=best_params["temp"],
                    top_k=best_params["top_k"],
                    top_p=best_params["top_p"],
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                    no_repeat_ngram_size=2
                )
                
                generated = outputs[0].tolist()[len(context):]
                # Ограничиваем длиной цели
                generated = generated[:len(target)]
            
            # Декодируем
            pred_text = tokenizer.decode(generated, skip_special_tokens=True)
            ref_text = tokenizer.decode(target, skip_special_tokens=True)
            
            # Убираем лишние пробелы
            pred_text = ' '.join(pred_text.split())
            ref_text = ' '.join(ref_text.split())
            
            predictions.append(pred_text)
            references.append(ref_text)
            
        except Exception as e:
            print(f"\n⚠ Ошибка при обработке текста {i}: {e}")
            continue
    
    # Вычисляем ROUGE
    if predictions:
        results = rouge.compute(
            predictions=predictions,
            references=references,
            use_stemmer=True,
            use_aggregator=True
        )
    else:
        results = {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}
        print("❌ Нет данных для оценки ROUGE")
    
    # 5. Выводим результаты
    print("\n" + "="*60)
    print("📊 ROUGE METRICS - DistilGPT2")
    print("="*60)
    print(f"Параметры: temp={best_params['temp']}, top_k={best_params['top_k']}")
    print(f"Образцов: {len(predictions)}")
    
    for key in ['rouge1', 'rouge2', 'rougeL']:
        if key in results:
            score = results[key]
            if hasattr(score, 'mid'):
                print(f"\n{key.upper():<10}")
                print(f"  F1:       {score.mid.fmeasure:.4f}")
                print(f"  Precision:{score.mid.precision:.4f}")
                print(f"  Recall:   {score.mid.recall:.4f}")
            else:
                print(f"{key.upper():<10}: {score:.4f}")
    
    print("="*60)
    
    # 6. Примеры предсказаний
    print("\n\n5. Примеры предсказаний (3/4 → 1/4):")
    print("="*60)
    
    for i in range(min(5, len(predictions))):
        # Получаем оригинальный текст
        original_text = texts[i] if i < len(texts) else f"Текст {i}"
        
        # Разделяем для демонстрации
        inputs = tokenizer.encode(original_text, return_tensors='pt')
        tokens = inputs[0].tolist()
        split_point = int(len(tokens) * 0.75)
        context = tokens[:split_point]
        
        context_text = tokenizer.decode(context, skip_special_tokens=True)
        
        print(f"\nПример {i+1}:")
        print(f"  Контекст (3/4): {context_text[:80]}...")
        print(f"  Цель (1/4):     {references[i][:80]}...")
        print(f"  DistilGPT2:     {predictions[i][:80]}...")
        print("-" * 60)
    
    # 7. Сравнение с LSTM
    print("\n\n6. Сравнение с LSTM моделью:")
    print("="*60)
    
    print("Наша LSTM (5 эпох обучения):")
    print("  ROUGE-1: 0.0377")
    print("  ROUGE-2: 0.0144")
    print("  ROUGE-L: 0.0350")
    
    print("\nDistilGPT2 (предобученная):")
    if 'rouge1' in results:
        if hasattr(results['rouge1'], 'mid'):
            r1 = results['rouge1'].mid.fmeasure
            r2 = results['rouge2'].mid.fmeasure
            rL = results['rougeL'].mid.fmeasure
        else:
            r1 = results['rouge1']
            r2 = results['rouge2']
            rL = results['rougeL']
        
        print(f"  ROUGE-1: {r1:.4f}")
        print(f"  ROUGE-2: {r2:.4f}")
        print(f"  ROUGE-L: {rL:.4f}")
        
        # Вычисляем улучшение
        improvement_1 = ((r1 - 0.0377) / 0.0377) * 100 if r1 > 0 else 0
        improvement_2 = ((r2 - 0.0144) / 0.0144) * 100 if r2 > 0 else 0
        improvement_L = ((rL - 0.0350) / 0.0350) * 100 if rL > 0 else 0
        
        print(f"\nУлучшение относительно LSTM:")
        print(f"  ROUGE-1: {improvement_1:+.1f}%")
        print(f"  ROUGE-2: {improvement_2:+.1f}%")
        print(f"  ROUGE-L: {improvement_L:+.1f}%")
    
    print("\n" + "="*60)
    print("✅ Оценка DistilGPT2 на датасете завершена")
    print("="*60)
    
    # Сохраняем результаты
    try:
        os.makedirs('models/transformer', exist_ok=True)
        import pandas as pd
        results_df = pd.DataFrame({
            'context': [texts[i] if i < len(texts) else '' for i in range(len(predictions))],
            'reference': references,
            'prediction': predictions
        })
        results_df.to_csv('models/transformer/distilgpt2_results.csv', index=False)
        print(f"💾 Результаты сохранены: models/transformer/distilgpt2_results.csv")
    except Exception as e:
        print(f"⚠ Не удалось сохранить результаты: {e}")
    
    return results

if __name__ == "__main__":
    evaluate_distilgpt2_on_dataset()