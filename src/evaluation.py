import torch
import json
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm
import numpy as np
import time

# Configuração de estilo global
sns.set_theme(style="white", context="notebook", palette="muted")

class ModelEvaluator:
    def __init__(self, model, tokenizer, device, output_dir="./advanced_metrics"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.output_dir = output_dir
        
        # Garante que o diretório de saída existe
        os.makedirs(self.output_dir, exist_ok=True)

    def extract_json(self, text):
        """
        Extração robusta de JSON, limpando alucinações comuns de LLMs.
        Inclui fallback para formato Key: Value se o JSON falhar.
        """
        try:
            # 1. Isolar a resposta do assistente
            if "### Assistant:" in text:
                text = text.split("### Assistant:")[1]
            
            # 2. Limpar markdown de código
            text = text.replace("```json", "").replace("```", "").strip()
            
            # 3. Remover alucinações de continuação (tokens de parada que vazaram)
            for stop_token in ["### User:", "### Review:", "User:", "Review:"]:
                if stop_token in text:
                    text = text.split(stop_token)[0].strip()
            
            # 4. Tentar encontrar os limites do objeto JSON
            start = text.find("{")
            end = text.rfind("}") + 1
            
            if start != -1 and end != -1:
                try:
                    json_str = text[start:end]
                    return json.loads(json_str)
                except:
                    pass # Falha no JSON, tenta fallback
            
            # 5. Fallback: Parsing de formato Key-Value
            # Exemplo: Sentiment Intensity: Positive
            data = {}
            key_map = {
                "Sentiment Intensity": "sentiment_intensity",
                "Urgency": "urgency_level",
                "Technical Category": "category_technical",
                "Efficacy": "product_efficacy",
                "Product Efficacy": "product_efficacy",
                "Customer Intent": "customer_intent"
            }
            
            lines = text.split('\n')
            for line in lines:
                if ":" in line:
                    key_part, val_part = line.split(":", 1)
                    key_clean = key_part.strip()
                    val_clean = val_part.strip()
                    
                    if key_clean in key_map:
                        data[key_map[key_clean]] = val_clean.lower()
            
            if len(data) >= 3:
                return data
                
            return None
        except:
            return None

    def evaluate(self, dataset, max_samples=None):
        """Roda inferência e retorna listas de Ground Truth e Predições"""
        y_true = []
        y_pred = []
        
        # Seleciona subconjunto ou dataset inteiro
        eval_data = dataset if max_samples is None else dataset.select(range(max_samples))
        
        print(f"Iniciando avaliação em {len(eval_data)} amostras...")
        print(f"Salvando resultados em: {self.output_dir}")
        
        valid_json_count = 0
        
        for sample in tqdm(eval_data, desc="Inferência"):
            # Parsing do Ground Truth
            try:
                ground_truth = json.loads(sample['ground_truth'])
            except:
                continue # Pula se o ground truth estiver corrompido
            
            # Preparar Prompt
            prompt = sample['text'].split("### Assistant:")[0] + "### Assistant:\n"
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            
            # Inferência
            with torch.no_grad(), torch.autocast("cuda"):
                outputs = self.model.generate(
                    **inputs, 
                    max_new_tokens=128, 
                    pad_token_id=self.tokenizer.eos_token_id,
                    do_sample=False # Determinístico para benchmark
                )
            
            # Decodificação e Extração
            output_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            prediction = self.extract_json(output_text)
            
            # Tratamento de Falhas
            if prediction:
                valid_json_count += 1
                # Normaliza chaves para garantir robustez
                y_pred.append(prediction)
            else:
                # Preenche com erro para não quebrar o alinhamento
                y_pred.append({k: "error" for k in ground_truth.keys()})
                
            y_true.append(ground_truth)
            
        print(f"\\nTaxa de JSON Válido: {valid_json_count/len(eval_data):.2%}")
        return y_true, y_pred

    def calculate_metrics(self, y_true, y_pred):
        """Calcula métricas (Acurácia) para cada campo sem plotar."""
        df_true = pd.DataFrame(y_true)
        df_pred = pd.DataFrame(y_pred)
        
        fields = [
            'sentiment_intensity', 'urgency_level', 'category_technical', 
            'product_efficacy', 'customer_intent'
        ]
        
        accuracies = {}
        for field in fields:
            if field not in df_true.columns: continue
            if field not in df_pred.columns: df_pred[field] = 'missing'
            
            y_t = df_true[field].astype(str).str.lower()
            y_p = df_pred[field].astype(str).str.lower()
            accuracies[field] = accuracy_score(y_t, y_p)
            
        return accuracies

    def print_metrics(self, y_true, y_pred):
        """Gera relatórios textuais e gráficos salvos"""
        
        df_true = pd.DataFrame(y_true)
        df_pred = pd.DataFrame(y_pred)
        
        accuracies = self.calculate_metrics(y_true, y_pred)
        
        for field, acc in accuracies.items():
            print(f"\\n{'='*20} MÉTRICAS: {field.upper()} {'='*20}")
            print(f"Acurácia: {acc:.2%}")
            
            y_t = df_true[field].astype(str).str.lower()
            y_p = df_pred[field].astype(str).str.lower()
            
            print(classification_report(y_t, y_p, zero_division=0))
            self.plot_confusion_matrix(y_t, y_p, field)
        
        self.plot_summary_metrics(accuracies)
            
    def plot_confusion_matrix(self, y_true, y_pred, field_name):
        """Plota e salva a matriz de confusão"""
        labels = sorted(list(set(y_true.unique()) | set(y_pred.unique())))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=labels, yticklabels=labels,
            cbar_kws={'label': 'Contagem'}
        )
        
        plt.title(f'Matriz de Confusão: {field_name}', fontsize=16, pad=20)
        plt.ylabel('Real', fontsize=12)
        plt.xlabel('Predito', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        filename = os.path.join(self.output_dir, f"confusion_matrix_{field_name}.png")
        plt.savefig(filename, dpi=300)
        print(f"   -> Salvo: {filename}")
        plt.close()

    def plot_summary_metrics(self, accuracies):
        """Plota e salva o comparativo de acurácias (Single Model)"""
        if not accuracies: return

        plt.figure(figsize=(12, 6))
        data = pd.DataFrame(list(accuracies.items()), columns=['Campo', 'Acurácia'])
        
        ax = sns.barplot(x='Campo', y='Acurácia', data=data, palette='viridis', hue='Campo', legend=False)
        
        plt.title('Performance Geral por Campo (Acurácia)', fontsize=16, pad=20)
        plt.ylim(0, 1.1)
        plt.axhline(y=0.7, color='r', linestyle='--', alpha=0.5, label='Meta (70%)')
        plt.legend(loc='upper right')
        
        for i, v in enumerate(data['Acurácia']):
            ax.text(i, v + 0.02, f'{v:.1%}', ha='center', fontweight='bold')
            
        plt.tight_layout()
        
        filename = os.path.join(self.output_dir, "summary_accuracy_chart.png")
        plt.savefig(filename, dpi=300)
        print(f"\\nResumo Geral salvo em: {filename}")
        plt.close()

    def plot_comparative_metrics(self, accuracies_base, accuracies_ft):
        """Plota comparativo Base vs Fine-Tuned com cores diferentes"""
        if not accuracies_base or not accuracies_ft: return

        data = []
        for field, acc in accuracies_base.items():
            data.append({'Campo': field, 'Acurácia': acc, 'Modelo': 'Base Model'})
        for field, acc in accuracies_ft.items():
            data.append({'Campo': field, 'Acurácia': acc, 'Modelo': 'Fine-Tuned'})
        
        df = pd.DataFrame(data)
        
        plt.figure(figsize=(14, 7))
        # Cores: Cinza (Base) vs Verde (Fine-Tuned)
        palette = {'Base Model': '#95a5a6', 'Fine-Tuned': '#2ecc71'}
        
        ax = sns.barplot(x='Campo', y='Acurácia', hue='Modelo', data=df, palette=palette)
        
        plt.title('Comparativo de Performance: Base vs Fine-Tuned', fontsize=16, pad=20)
        plt.ylim(0, 1.15)
        plt.axhline(y=0.7, color='r', linestyle='--', alpha=0.5, label='Meta (70%)')
        plt.legend(loc='upper right')
        
        for container in ax.containers:
            ax.bar_label(container, fmt='%.1f%%', padding=3, fontsize=10, fontweight='bold')
            
        plt.tight_layout()
        filename = os.path.join(self.output_dir, "comparative_accuracy_chart.png")
        plt.savefig(filename, dpi=300)
        print(f"\\nGráfico Comparativo salvo em: {filename}")
        plt.close()

def benchmark_latency(model, tokenizer, dataset, num_samples=100):
    """
    Mede a latência de inferência (tempo por amostra) e throughput.
    """
    print(f"\\n=== BENCHMARK DE LATÊNCIA (Amostras: {num_samples}) ===")
    
    # Seleciona amostras aleatórias
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    eval_data = dataset.select(indices)
    
    device = model.device
    model.eval()
    
    sample_times = []
    total_tokens = 0
    total_time = 0
    
    # Warmup (aquecimento da GPU)
    print("Aquecendo GPU...")
    dummy_input = tokenizer("Warmup", return_tensors="pt").to(device)
    with torch.no_grad():
        model.generate(**dummy_input, max_new_tokens=10)
        
    print("Iniciando medição...")
    for sample in tqdm(eval_data, desc="Benchmarking"):
        prompt = sample['text'].split("### Assistant:")[0] + "### Assistant:\\n"
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        # Inicia contagem
        start_event.record()
        
        # Gerar
        with torch.no_grad(), torch.autocast("cuda"):
            outputs = model.generate(
                **inputs, 
                max_new_tokens=128, 
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False
            )
            
        end_event.record()
        torch.cuda.synchronize() # Espera a GPU terminar de verdade
        
        # Tempo em segundos
        elapsed_time_sec = start_event.elapsed_time(end_event) / 1000.0
        sample_times.append(elapsed_time_sec)
        
        # Contagem de tokens gerados (apenas os novos)
        num_input_tokens = inputs['input_ids'].shape[1]
        num_total_tokens = outputs.shape[1]
        new_tokens = num_total_tokens - num_input_tokens
        
        total_time += elapsed_time_sec
        total_tokens += new_tokens

    # Métricas
    avg_latency = np.mean(sample_times)
    avg_tokens_sec = total_tokens / total_time if total_time > 0 else 0
    
    print("\\nRESULTADOS DE PERFORMANCE:")
    print(f"Tempo Total: {total_time:.2f}s")
    print(f"Tokens Gerados Totais: {total_tokens}")
    print("-" * 30)
    print(f"Latência Média por Request: {avg_latency:.4f} s/req")
    print(f"Throughput (Velocidade):    {avg_tokens_sec:.2f} tokens/segundo")
    print("-" * 30)
    
    # Gráfico de Latência
    plt.figure(figsize=(10, 5))
    plt.plot(sample_times, marker='o', linestyle='-', color='#e74c3c')
    plt.title('Latência de Inferência por Amostra')
    plt.xlabel('Amostra')
    plt.ylabel('Tempo (segundos)')
    plt.grid(True, alpha=1)
    
    # Garante que o diretório existe antes de salvar
    output_dir = "./advanced_metrics"
    os.makedirs(output_dir, exist_ok=True)
    
    save_path = os.path.join(output_dir, "latency_chart.png")
    plt.savefig(save_path, dpi=300)
    print(f"Gráfico de latência salvo em: {save_path}")
