"""
med_rag_system — медицинское RAG через OpenAI-совместимый API (ProxyAPI) и cache.json.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from .internal_knowledge import ensure_internal_docs
from .medical_vector_store import MedicalVectorStore
from .openai_proxy_client import OpenAIProxyClient
from .response_cache import ResponseCache

MEDICAL_SYSTEM_PROMPT = (
    "Ты — медицинский эксперт. Отвечай только по тексту предоставленного контекста. "
    "Если информации нет — пиши «Данных недостаточно». Укажи источник (имя файла)."
)


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def build_context_block(docs: list) -> str:
    parts = []
    for d in docs:
        src = d.get("source") or "неизвестно"
        parts.append(f"--- Файл: {src} ---\n{d.get('text', '').strip()}")
    return "\n\n".join(parts)


def run_rag_answer(
    client: OpenAIProxyClient,
    question: str,
    context_docs: list,
    model: str,
) -> tuple[str, str]:
    """Возвращает (текст ответа LLM, имя основного источника)."""
    primary_source = (
        context_docs[0].get("source", "неизвестно") if context_docs else "нет контекста"
    )
    ctx = build_context_block(context_docs) if context_docs else "(контекст пуст)"
    user_content = (
        f"Контекст из внутренних документов:\n{ctx}\n\nВопрос: {question}\n\n"
        "Сформулируй ответ по правилам системного промпта."
    )
    messages = [
        {"role": "system", "content": MEDICAL_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    answer = client.chat_completion(messages=messages, model=model, temperature=0.2, max_tokens=800)
    return answer.strip(), primary_source


def print_formatted(question: str, answer: str, source: str, status: str) -> None:
    print()
    print(f"> ВОПРОС: {question}")
    print()
    print(f"ОТВЕТ: {answer}")
    print(f"ИСТОЧНИК: {source}")
    print(f"СТАТУС: {status}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Медицинский RAG (OpenAI-compatible API + cache.json)")
    parser.add_argument(
        "-q",
        "--question",
        help="Один вопрос в non-interactive режиме",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Пересоздать коллекцию ChromaDB и проиндексировать internal_docs заново",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(args.verbose)

    root = Path(__file__).resolve().parent.parent
    load_dotenv(root / ".env")
    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        logging.error("Задайте OPENAI_API_KEY в окружении или .env (ключ ProxyAPI)")
        sys.exit(1)

    workdir = Path.cwd()
    docs_dir = ensure_internal_docs(workdir)
    cache_path = workdir / "cache.json"

    oa = OpenAIProxyClient()
    try:
        oa.verify_reachable()
        logging.info("OpenAI-compatible API доступен (%s)", oa.base_url)
    except Exception as e:
        logging.error("%s", e)
        sys.exit(1)

    cache = ResponseCache(cache_path)
    n_cached = cache.load()
    logging.info("Кэш загружен (%s записей)", n_cached)

    store = MedicalVectorStore(llm_client=oa)
    store.index_directory(docs_dir, force_reindex=args.reindex)

    model = oa.chat_model

    def process_question(q: str) -> None:
        q = q.strip()
        if not q:
            return
        hit = cache.get(q)
        if hit:
            ans = f"[ИЗ КЭША] {hit['answer']}"
            print_formatted(q, ans, hit["source"], "Из кэша")
            return
        ctx_docs = store.search(q, top_k=4)
        answer, src = run_rag_answer(oa, q, ctx_docs, model=model)
        primary = src
        if ctx_docs:
            sources = list(dict.fromkeys(d.get("source") for d in ctx_docs if d.get("source")))
            if len(sources) > 1:
                primary = ", ".join(sources[:3])
        cache.set(q, answer, primary)
        logging.info("Новый ответ записан в %s", cache_path)
        print_formatted(q, answer, primary, "Новый ответ")

    if args.question:
        process_question(args.question)
        return

    print("Медицинский RAG. Введите вопрос (пустая строка — выход).")
    while True:
        try:
            line = input("Вопрос: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            break
        process_question(line)


if __name__ == "__main__":
    main()

