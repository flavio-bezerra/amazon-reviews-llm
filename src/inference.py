import torch
import json

def predict_customer_insight(review_text, model, tokenizer, device):
    """
    Recebe um review bruto e retorna um objeto Python (dict) estruturado.
    """
    prompt = f"""### User:
Analyze the beauty review. Extract granular insights including sentiment intensity, urgency, technical category, efficacy, and customer intent.

Review: "{review_text}"

### Assistant:
"""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad(), torch.autocast("cuda"): # Autocast para resolver erro de dtype
        outputs = model.generate(
            **inputs, 
            max_new_tokens=128, 
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True, # Sampling para variedade se necessário, ou False para precisão
            temperature=0.1 # Baixa temperatura para outputs mais determinísticos e estruturados
        )
    
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # --- Lógica Robusta de Extração ---
    try:
        text = result
        # 1. Isolar a resposta do assistente
        if "### Assistant:" in text:
            text = text.split("### Assistant:")[1]
        
        # 2. Limpar markdown de código
        text = text.replace("```json", "").replace("```", "").strip()
        
        # 3. Remover alucinações de continuação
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
        data = {}
        key_map = {
            "Sentiment Intensity": "sentiment_intensity",
            "Sentiment Analysis": "sentiment_intensity",
            "Sentiment": "sentiment_intensity",
            "Urgency": "urgency_level",
            "Urgency Analysis": "urgency_level",
            "Urgency Level": "urgency_level",
            "Technical Category": "category_technical",
            "Topic": "category_technical",
            "Topic Analysis": "category_technical",
            "Category": "category_technical",
            "Efficacy": "product_efficacy",
            "Product Efficacy": "product_efficacy",
            "Customer Intent": "customer_intent",
            "Intent": "customer_intent"
        }
        
        lines = text.split('\n')
        for line in lines:
            if ":" in line:
                key_part, val_part = line.split(":", 1)
                
                # Remove numeração (ex: "1. Sentiment")
                key_clean = key_part.strip()
                if key_clean and key_clean[0].isdigit():
                    parts = key_clean.split('.', 1)
                    if len(parts) > 1:
                        key_clean = parts[1].strip()
                
                val_clean = val_part.strip()
                
                if key_clean in key_map:
                    data[key_map[key_clean]] = val_clean.lower()
        
        if len(data) >= 3:
            return data
            
        return {"error": "Failed to parse JSON", "raw_output": result}
    except Exception as e:
        return {"error": f"Extraction failed: {str(e)}", "raw_output": result}
