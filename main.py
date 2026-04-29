"""
DocuBot Pro — interactive CLI.

Modes
-----
1  Conversation (RAG)   Multi-turn Q&A. Answers are synthesised by OpenAI
                        from retrieved documentation sections, with full
                        source citations and a confidence label.
2  Retrieval only       Shows raw ranked chunks — no LLM involved.
                        Every byte of the answer comes directly from the docs.
3  Evaluate retrieval   Runs the evaluation harness and prints Hit@k,
                        Precision@k, and MRR against the labelled query set.
q  Quit

Conversation mode commands
--------------------------
  clear   Reset conversation history (start a fresh thread)
  back    Return to the main menu
"""

import sys
from dotenv import load_dotenv

load_dotenv()

from docubot import DocuBot
from llm_client import OpenAIClient
from evaluation import evaluate_retrieval, print_eval_results


# ------------------------------------------------------------------
# Terminal colour helpers (degrade gracefully when colour is off)
# ------------------------------------------------------------------
_GREEN  = "\033[92m"
_YELLOW = "\033[93m"
_RED    = "\033[91m"
_BOLD   = "\033[1m"
_DIM    = "\033[2m"
_RESET  = "\033[0m"

_CONF_COLOR = {
    "high":   _GREEN,
    "medium": _YELLOW,
    "low":    _RED,
    "none":   _RED,
}


def _conf_badge(conf: str) -> str:
    color = _CONF_COLOR.get(conf, "")
    return f"{color}{_BOLD}[{conf.upper()} CONFIDENCE]{_RESET}"


def _hr(char: str = "─", width: int = 56) -> str:
    return char * width


# ------------------------------------------------------------------
# LLM client setup
# ------------------------------------------------------------------

def _try_llm_client():
    try:
        client = OpenAIClient()
        return client, True
    except RuntimeError as exc:
        print(f"{_YELLOW}Warning:{_RESET} LLM features disabled — {exc}\n")
        return None, False


# ------------------------------------------------------------------
# Response display
# ------------------------------------------------------------------

def _print_response(resp, show_sources: bool = True) -> None:
    print()
    print(_conf_badge(resp.confidence))
    print()
    print(resp.answer)
    print()
    if show_sources and resp.sources:
        print(f"{_DIM}Sources:{_RESET}")
        for src in resp.sources:
            bar = "█" * int(src.coverage * 10) + "░" * (10 - int(src.coverage * 10))
            print(
                f"  {_DIM}·{_RESET} {src.chunk_id}"
                f"  {_DIM}coverage {bar} {src.coverage:.0%}{_RESET}"
            )
    print()


# ------------------------------------------------------------------
# Mode: conversation (RAG)
# ------------------------------------------------------------------

def _run_conversation(bot, has_llm: bool) -> None:
    if not has_llm:
        print(f"\n{_RED}RAG mode requires OPENAI_API_KEY.{_RESET}\n")
        return

    print(f"\n{_BOLD}Conversation mode{_RESET} — ask anything about the docs.")
    print(f"{_DIM}Commands: 'clear' to reset history · 'back' to return to menu{_RESET}\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query:
            continue

        if query.lower() == "back":
            break

        if query.lower() == "clear":
            bot.clear_history()
            print(f"{_DIM}[Conversation history cleared]{_RESET}\n")
            continue

        resp = bot.ask(query)
        _print_response(resp)


# ------------------------------------------------------------------
# Mode: retrieval only
# ------------------------------------------------------------------

def _run_retrieval(bot) -> None:
    print(f"\n{_BOLD}Retrieval-only mode{_RESET} — ranked documentation chunks, no LLM.")
    print(f"{_DIM}Type 'back' to return to the menu.{_RESET}\n")

    while True:
        try:
            query = input("Query: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not query:
            continue

        if query.lower() == "back":
            break

        results = bot.retrieve(query, top_k=4)

        if not results:
            print(f"{_DIM}No relevant chunks found.{_RESET}\n")
            continue

        print(f"\n{_DIM}Top {len(results)} chunks:{_RESET}\n")
        for rank, r in enumerate(results, 1):
            preview = r.text[:280].replace("\n", " ")
            bar = "█" * int(r.coverage * 10) + "░" * (10 - int(r.coverage * 10))
            print(f"  [{rank}] {_BOLD}{r.chunk_id}{_RESET}")
            print(
                f"       score={r.score:.5f}  "
                f"coverage {bar} {r.coverage:.0%}"
            )
            print(f"       {_DIM}{preview}…{_RESET}")
            print()


# ------------------------------------------------------------------
# Mode: evaluate
# ------------------------------------------------------------------

def _run_eval(bot) -> None:
    print(f"\n{_DIM}Running retrieval evaluation…{_RESET}\n")
    metrics = evaluate_retrieval(bot)
    print_eval_results(metrics)
    input("Press Enter to continue.")


# ------------------------------------------------------------------
# Main menu
# ------------------------------------------------------------------

def _print_menu(has_llm: bool) -> None:
    print(_hr())
    print("Choose a mode:")
    if has_llm:
        print("  1)  Conversation  (RAG — retrieval + Gemini)")
    else:
        print(f"  1)  Conversation  {_DIM}[unavailable — no GEMINI_API_KEY]{_RESET}")
    print("  2)  Retrieval only  (no LLM)")
    print("  3)  Evaluate retrieval  (Hit@k · Precision@k · MRR)")
    print("  q)  Quit")
    print(_hr())


def main() -> None:
    print()
    print(_hr("═"))
    print(f"  {_BOLD}DocuBot Pro{_RESET} — Grounded Documentation Assistant")
    print(_hr("═"))
    print()

    llm_client, has_llm = _try_llm_client()
    bot = DocuBot(llm_client=llm_client)

    n_chunks = len(bot._all_chunks)
    n_files = len({cid.split("#")[0] for cid, _ in bot._all_chunks})
    print(f"Indexed {n_files} document(s) → {n_chunks} sections\n")

    while True:
        _print_menu(has_llm)
        try:
            choice = input("\nChoice: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            sys.exit(0)

        if choice == "q":
            print("Goodbye.")
            sys.exit(0)
        elif choice == "1":
            _run_conversation(bot, has_llm)
        elif choice == "2":
            _run_retrieval(bot)
        elif choice == "3":
            _run_eval(bot)
        else:
            print(f"\n{_DIM}Unknown choice — enter 1, 2, 3, or q.{_RESET}\n")


if __name__ == "__main__":
    main()
