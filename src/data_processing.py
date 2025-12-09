import json

def generate_robust_granular_insight(review_text, score):
    """
    Gera insights com lógica de intervalos para robustez (suporta floats como 3.5, 4.2).
    """
    # Valores padrão
    sentiment = "neutral"
    urgency = "low"
    category = "general"
    efficacy = "unknown"
    intent = "neutral"

    try:
        score = float(score)
    except:
        score = 3.0

    text_lower = str(review_text).lower()

    # --- 1. Lógica Granular por Intervalos (Robustez para Floats) ---
    
    # Faixa [0.0 até 1.9] -> Muito Negativo (Cobre nota 1 e 1.5)
    if score < 2.0:
        sentiment = "very_negative"
        urgency = "high"
        efficacy = "ineffective"
    
    # Faixa [2.0 até 2.9] -> Negativo (Cobre nota 2 e 2.5)
    elif 2.0 <= score < 3.0:
        sentiment = "negative"
        urgency = "medium"
        efficacy = "poor"
        
    # Faixa [3.0 até 3.9] -> Misto (Cobre nota 3 e 3.5)
    elif 3.0 <= score < 4.0:
        sentiment = "mixed"
        urgency = "low"
        efficacy = "average"
        
    # Faixa [4.0 até 4.9] -> Positivo (Cobre nota 4 e 4.5)
    elif 4.0 <= score < 5.0:
        sentiment = "positive"
        urgency = "none"
        efficacy = "good"
        
    # Faixa [>= 5.0] -> Muito Positivo
    else: 
        sentiment = "very_positive"
        urgency = "none"
        efficacy = "excellent"

    # --- 2. Refinamento Contextual (Texto sobrepõe a Nota) ---
    
    # [CRÍTICO] Saúde (Sempre vence a nota)
    keys_health = ['rash', 'burn', 'allergy', 'redness', 'itch', 'infection', 'pain']
    if any(x in text_lower for x in keys_health):
        category = "adverse_reaction"
        urgency = "critical" 
        sentiment = "negative" 

    # [LOGÍSTICA] Danos
    elif any(x in text_lower for x in ['broken', 'leak', 'spilled', 'empty', 'shattered']):
        category = "damaged_shipping"
        if urgency in ["none", "low"]:
            urgency = "high" # Upgrade de urgência para dano físico

    # [SUBJETIVO] Cheiro/Textura
    elif any(x in text_lower for x in ['smell', 'scent', 'stink', 'odor']):
        category = "fragrance_issue"
        # Cheiro ruim não é urgente, a menos que seja químico/perigoso
        if "chemical" in text_lower or "gas" in text_lower:
            urgency = "high"
            
    elif any(x in text_lower for x in ['greasy', 'sticky', 'drying', 'oily']):
        category = "texture_feel"

    # [PREÇO]
    elif any(x in text_lower for x in ['price', 'expensive', 'worth', 'money']):
        category = "value_for_money"

    # --- 3. Intenção ---
    keys_return = ['return', 'refund', 'money back']
    keys_rebuy = ['buy again', 'repurchase', 'holy grail', 'staple']
    
    if any(x in text_lower for x in keys_return):
        intent = "churn_return"
        if urgency == "low": urgency = "medium"
    elif any(x in text_lower for x in keys_rebuy):
        intent = "loyalty_repurchase"
    elif score >= 4.0:
        intent = "retain"
    elif score < 2.0: # Ajustado para intervalo também
        intent = "churn_risk"

    target_json = {
        "sentiment_intensity": sentiment,
        "urgency_level": urgency,
        "category_technical": category,
        "product_efficacy": efficacy,
        "customer_intent": intent
    }

    return json.dumps(target_json, ensure_ascii=False)

def format_instruction(sample):
    title = sample.get('title', '')
    text = sample.get('text', '')
    full_review = f"{title}. {text}"
    rating = sample.get('rating', 3.0)

    output_json = generate_robust_granular_insight(full_review, rating)

    prompt = f"""### User:
Analyze the beauty review. Extract granular insights including sentiment intensity, urgency, technical category, efficacy, and customer intent.

Review: "{full_review}"

### Assistant:
{output_json}"""

    return {"text": prompt, "ground_truth": output_json}
