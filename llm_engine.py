import math
import re
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

from data import CATEGORIES, DEFAULT_KNOWLEDGE_BASE, DEFAULT_FEW_SHOT_EXAMPLES

DEFAULT_ZERO_SHOT_PROMPT = (
    "Ти — експертна система класифікації технічних навчальних текстів з комп'ютерних наук.\n"
    "Твоє завдання — класифікувати наданий текст виключно за однією з 4-х категорій:\n"
    "- програмування\n"
    "- штучний інтелект\n"
    "- бази даних\n"
    "- комп'ютерні мережі\n\n"
    "Вимога:\n"
    "Відповідай тільки назвою однієї з цих чотирьох категорій у нижньому регістрі. "
    "Не додавай привітань, пояснень, лапок чи розділових знаків.\n\n"
    "Текст для класифікації:\n\"{text}\"\n\n"
    "Категорія:"
)

DEFAULT_RAG_PROMPT = (
    "Ти — експертна система класифікації навчальних текстів з IT.\n"
    "Для точної класифікації тобі надано релевантний фрагмент з бази знань.\n\n"
    "База знань (контекст):\n"
    "{context}\n\n"
    "Доступні категорії:\n"
    "- програмування\n"
    "- штучний інтелект\n"
    "- бази даних\n"
    "- комп'ютерні мережі\n\n"
    "Керуючись наведеним контекстом, класифікуй наступний текст.\n"
    "Відповідай лише однією назвою категорії у нижньому регістрі без додаткових слів чи знаків.\n\n"
    "Текст для класифікації:\n\"{text}\"\n\n"
    "Категорія:"
)

DEFAULT_FEW_SHOT_INTRO = (
    "Ти — модель, адаптована для класифікації навчальних IT-текстів.\n"
    "Категорії: програмування, штучний інтелект, бази даних, комп'ютерні мережі.\n\n"
    "Приклади розмітки:\n"
)


class SimpleTfidfRetriever:
    def __init__(self, documents: Dict[str, str]):
        self.doc_keys = list(documents.keys())
        self.doc_texts = list(documents.values())
        self.vocab = {}
        self.idf = {}
        self.doc_vectors = []
        self._fit()

    def _tokenize(self, text: str) -> List[str]:
        tokens = re.findall(r'[a-zA-Zа-яА-ЯіїєґІЇЄҐ0-9_]+', text.lower())
        return [t for t in tokens if len(t) > 2]

    def _fit(self):
        tokenized_docs = [self._tokenize(doc) for doc in self.doc_texts]
        n_docs = len(tokenized_docs)

        unique_words = set(w for doc in tokenized_docs for w in doc)
        self.vocab = {w: i for i, w in enumerate(sorted(unique_words))}

        df = Counter()
        for doc in tokenized_docs:
            for w in set(doc):
                df[w] += 1

        for w, idx in self.vocab.items():
            self.idf[w] = math.log((1 + n_docs) / (1 + df[w])) + 1.0

        self.doc_vectors = [self._vectorize(doc) for doc in tokenized_docs]

    def _vectorize(self, tokens: List[str]) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=float)
        tf = Counter(tokens)
        total = len(tokens) if tokens else 1

        for w, count in tf.items():
            if w in self.vocab:
                idx = self.vocab[w]
                vec[idx] = (count / total) * self.idf[w]

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def search(self, query: str) -> Tuple[str, str, float]:
        query_tokens = self._tokenize(query)
        query_vec = self._vectorize(query_tokens)

        best_score = -1.0
        best_idx = 0

        for idx, doc_vec in enumerate(self.doc_vectors):
            score = float(np.dot(query_vec, doc_vec))
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_score < 0:
            best_score = 0.0

        return self.doc_keys[best_idx], self.doc_texts[best_idx], best_score


def retrieve_relevant_chunk(query: str, knowledge_base: Dict[str, str]) -> Tuple[str, str, float]:
    retriever = SimpleTfidfRetriever(knowledge_base)
    return retriever.search(query)


def normalize_category_output(raw_text: str) -> str:
    if not raw_text:
        return "невизначено"

    cleaned = raw_text.strip().lower()
    cleaned = re.sub(r'[*`"\'#_]', '', cleaned)
    cleaned = re.sub(r'^(відповідь|категорія|клас|category|result)[:\s\-]+', '', cleaned).strip()

    for cat in CATEGORIES:
        if cleaned == cat:
            return cat

    for cat in CATEGORIES:
        if cat in cleaned:
            return cat

    if "програм" in cleaned or "код" in cleaned or "software" in cleaned:
        return "програмування"
    if "штучн" in cleaned or "інтелект" in cleaned or "ai" in cleaned or "нейрон" in cleaned or "machine" in cleaned:
        return "штучний інтелект"
    if "баз" in cleaned or "дан" in cleaned or "sql" in cleaned or "database" in cleaned:
        return "бази даних"
    if "мереж" in cleaned or "network" in cleaned or "протокол" in cleaned:
        return "комп'ютерні мережі"

    return cleaned[:30]


def build_zero_shot_prompt(text: str, custom_template: Optional[str] = None) -> str:
    template = custom_template or DEFAULT_ZERO_SHOT_PROMPT
    if "{text}" in template:
        return template.format(text=text)
    return f"{template}\n\nТекст для класифікації:\n\"{text}\"\n\nКатегорія:"


def build_rag_prompt(text: str, context: str, custom_template: Optional[str] = None) -> str:
    template = custom_template or DEFAULT_RAG_PROMPT
    return template.format(context=context, text=text)


def build_few_shot_prompt(text: str, examples: List[Dict[str, str]], intro_text: Optional[str] = None) -> str:
    intro = intro_text or DEFAULT_FEW_SHOT_INTRO
    prompt_lines = [intro.strip(), ""]

    for i, ex in enumerate(examples, start=1):
        prompt_lines.append(f"Приклад {i}:")
        prompt_lines.append(f"Вхідний текст: \"{ex['text']}\"")
        prompt_lines.append(f"Категорія: {ex['category']}\n")

    prompt_lines.append("Завдання для класифікації:")
    prompt_lines.append(f"Вхідний текст: \"{text}\"")
    prompt_lines.append("Категорія:")

    return "\n".join(prompt_lines)


def _classify_with_mock(
    text: str,
    approach: str,
    knowledge_base: Dict[str, str],
    few_shot_examples: List[Dict[str, str]]
) -> Tuple[str, str, Dict]:
    text_lower = text.lower()

    cat_keywords = {
        "програмування": [
            "патерн", "factory", "клас", "реалізаці", "об'єкт", "алгоритм", "quicksort",
            "сортуван", "код", "функці", "парадигм", "стек", "пам'ят", "ооп", "модульн", "рекурсивн"
        ],
        "штучний інтелект": [
            "перцептрон", "adam", "навчан", "learning", "нейромереж", "нейрон", "transformer",
            "self-attention", "токен", "градієнт", "втрат", "loss", "машинн", "deep learning", "модел"
        ],
        "бази даних": [
            "індекс", "b-tree", "join", "таблиц", "реляційн", "схем", "3nf", "нормалізаці",
            "залежност", "аномалі", "пул", "з'єднан", "connection pooling", "транзакці", "repeatable read", "субд", "sql"
        ],
        "комп'ютерні мережі": [
            "рукостискан", "handshake", "syn", "ack", "osi", "рівн", "транспортн", "маршрутизатор",
            "bgp", "автономн", "систем", "інтернет", "dns", "домен", "ip-адрес", "udp", "порт", "пакет", "мереж"
        ]
    }

    scores = {}
    for cat, kws in cat_keywords.items():
        score = sum(1.5 if kw in text_lower else 0 for kw in kws)
        scores[cat] = score

    if approach == "Prompt Engineering":
        best_cat = max(scores, key=scores.get)
        raw = f"{best_cat}"
        meta = {"reasoning": f"Zero-shot аналіз відніс текст до '{best_cat}'"}
        return best_cat, raw, meta

    elif approach == "RAG":
        retrieved_cat, retrieved_text, sim_score = retrieve_relevant_chunk(text, knowledge_base)
        scores[retrieved_cat] = scores.get(retrieved_cat, 0) + 4.0
        best_cat = max(scores, key=scores.get)

        snippet = retrieved_text[:160] + "..." if len(retrieved_text) > 160 else retrieved_text
        raw = f"{best_cat}"
        meta = {
            "retrieved_category": retrieved_cat,
            "retrieved_score": round(sim_score, 4),
            "retrieved_snippet": snippet,
            "reasoning": f"RAG ретривер знайшов контекст категорії '{retrieved_cat}' (подібність: {sim_score:.3f})."
        }
        return best_cat, raw, meta

    elif approach == "Fine-tuning":
        example_scores = {c: 0.0 for c in CATEGORIES}
        for ex in few_shot_examples:
            ex_words = set(re.findall(r'\w+', ex["text"].lower()))
            text_words = set(re.findall(r'\w+', text_lower))
            overlap = len(ex_words.intersection(text_words))
            example_scores[ex["category"]] += overlap * 2.0

        for cat in CATEGORIES:
            scores[cat] += example_scores.get(cat, 0.0)

        best_cat = max(scores, key=scores.get)
        raw = f"{best_cat}"
        meta = {"reasoning": f"Few-shot класифікував текст як '{best_cat}' на основі прикладів."}
        return best_cat, raw, meta

    return "програмування", "програмування", {}


def _call_gemini_api(prompt: str, api_key: str, model_name: str = "gemini-2.5-flash") -> str:
    if not GENAI_AVAILABLE:
        raise ImportError("Бібліотека google-genai не встановлена.")

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=64
        )
    )
    if hasattr(response, "text") and response.text:
        return response.text.strip()
    return ""


def run_classification(
    text: str,
    approach: str,
    api_key: Optional[str] = None,
    use_mock: bool = True,
    knowledge_base: Optional[Dict[str, str]] = None,
    few_shot_examples: Optional[List[Dict[str, str]]] = None,
    custom_zero_shot_prompt: Optional[str] = None,
    custom_rag_prompt: Optional[str] = None,
    model_name: str = "gemini-2.5-flash"
) -> Dict:
    kb = knowledge_base or DEFAULT_KNOWLEDGE_BASE
    fs = few_shot_examples or DEFAULT_FEW_SHOT_EXAMPLES

    start_time = time.time()
    rag_info = None

    if approach == "Prompt Engineering":
        prompt = build_zero_shot_prompt(text, custom_zero_shot_prompt)
    elif approach == "RAG":
        retrieved_cat, retrieved_text, sim_score = retrieve_relevant_chunk(text, kb)
        rag_info = {
            "retrieved_category": retrieved_cat,
            "retrieved_snippet": retrieved_text,
            "similarity_score": round(sim_score, 4)
        }
        prompt = build_rag_prompt(text, retrieved_text, custom_rag_prompt)
    elif approach == "Fine-tuning":
        prompt = build_few_shot_prompt(text, fs)
    else:
        prompt = build_zero_shot_prompt(text)

    if use_mock or not api_key:
        time.sleep(0.04)
        pred_cat, raw_resp, mock_meta = _classify_with_mock(text, approach, kb, fs)
        latency = round(time.time() - start_time, 3)

        if approach == "RAG" and not rag_info:
            rag_info = {
                "retrieved_category": mock_meta.get("retrieved_category", "програмування"),
                "similarity_score": mock_meta.get("retrieved_score", 0.85),
                "retrieved_snippet": mock_meta.get("retrieved_snippet", "")
            }

        return {
            "approach": approach,
            "predicted_category": pred_cat,
            "raw_response": raw_resp,
            "prompt_used": prompt,
            "is_mock": True,
            "success": True,
            "error": None,
            "latency_sec": latency,
            "rag_info": rag_info
        }

    try:
        raw_resp = _call_gemini_api(prompt=prompt, api_key=api_key, model_name=model_name)
        pred_cat = normalize_category_output(raw_resp)
        latency = round(time.time() - start_time, 3)

        return {
            "approach": approach,
            "predicted_category": pred_cat,
            "raw_response": raw_resp,
            "prompt_used": prompt,
            "is_mock": False,
            "success": True,
            "error": None,
            "latency_sec": latency,
            "rag_info": rag_info
        }
    except Exception as e:
        latency = round(time.time() - start_time, 3)
        return {
            "approach": approach,
            "predicted_category": "помилка",
            "raw_response": "",
            "prompt_used": prompt,
            "is_mock": False,
            "success": False,
            "error": str(e),
            "latency_sec": latency,
            "rag_info": rag_info
        }
