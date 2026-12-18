#!/usr/bin/env python3
"""InferenceBay operator tool: plan a bulk load, probe providers, show spend.

    python scripts/inference-bay.py plan --books 300 --pages 250 --figures 40
    python scripts/inference-bay.py probe --providers hetzner,novita
    python scripts/inference-bay.py usage

``plan`` and ``usage`` are free and offline. ``probe`` makes a few tiny paid calls
and compares each provider's vectors with the first one. It never touches the
index. Keys come from the environment and are never printed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import inference_bay as bay  # noqa: E402
from rag.inference_ledger import BayError  # noqa: E402

# Vectors from two BGE-M3 runtimes should be nearly identical.
MIN_COSINE = 0.99
SAMPLES = (
    "Obecní dům v Praze je významná secesní stavba z let 1905 až 1912.",
    "Průčelí zdobí mozaika Hold Praze podle návrhu Karla Špillara.",
    "Das Gemeindehaus ist ein bedeutender Jugendstilbau in Prag.",
    "Vila byla postavena pro továrníka podle plánů Jana Kotěry.",
    "Obr. 12. Štuková výzdoba s rostlinnými motivy nad vchodem.",
    "Recept na bramborovou polévku s houbami a majoránkou.",
)
CAPTION_PROMPT = (
    {
        "role": "system",
        "content": 'Return one JSON object {"caption": string} in Czech, using only '
        "the supplied source.",
    },
    {"role": "user", "content": f"SOURCES:\n[0]: {SAMPLES[4]}"},
)


def cosine(a: list[float], b: list[float]) -> float:
    """Return the cosine similarity of two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.hypot(*a) * math.hypot(*b))


def plan(args: argparse.Namespace) -> int:
    """Print estimated cost and duration per provider for a bulk load."""
    pages = args.books * args.pages
    embed_tokens = pages * args.page_tokens
    embed_calls = math.ceil(embed_tokens / args.chunk_tokens / args.batch)
    captions = args.books * min(args.figures, args.calls_per_doc)
    print(
        f"{args.books} books, {pages} pages: {embed_tokens / 1e6:.1f}M embedding "
        f"tokens in {embed_calls} calls; {captions} captions"
    )
    header = f"{'provider':<11}{'job':<10}{'cost':>12}{'hours':>8}  note"
    print(header)
    for provider in bay.registry().values():
        for role, calls, tin, tout, seconds, workers in (
            ("embed", embed_calls, embed_tokens, 0, args.embed_seconds, args.workers),
            (
                "chat",
                captions,
                captions * args.caption_in,
                captions * args.caption_out,
                args.chat_seconds,
                args.workers,
            ),
        ):
            model = provider.model(role)  # type: ignore[arg-type]
            if not model or provider.local:
                continue
            rate = 60.0 * workers / seconds
            if provider.rpm:
                rate = min(rate, provider.rpm)
            notes = []
            if provider.price(model) is None:
                money = "unknown"
            else:
                amount = bay.cost(provider, model, tin, tout)
                money = f"{amount:.2f} {provider.currency}"
                cap = provider.monthly_cap
                if cap is not None and amount > cap:
                    notes.append(f"over the {cap:g} {provider.currency} monthly cap")
            print(
                f"{provider.id:<11}{role:<10}{money:>12}{calls / rate / 60:>8.1f}  "
                + "; ".join(notes)
            )
    return 0


def probe(args: argparse.Namespace) -> int:
    """Call each provider once per role and compare embedding vectors."""
    providers = bay.registry()
    names = [n.strip() for n in args.providers.split(",") if n.strip()]
    unknown = [n for n in names if n not in providers]
    if unknown:
        print(f"unknown provider: {', '.join(unknown)}")
        return 2
    reference: tuple[str, list[list[float]]] | None = None
    failed = False
    for name in names:
        provider = providers[name]
        for role in ("embed", "chat"):
            if not provider.model(role):  # type: ignore[arg-type]
                continue
            reason = bay.blocked_reason(provider, role)  # type: ignore[arg-type]
            try:
                if reason:
                    raise BayError(reason)
                if role == "chat":
                    reply = bay.chat_once(provider, CAPTION_PROMPT, max_tokens=400)
                    json.loads(reply.text)
                    print(f"{name} chat: ok ({reply.model}) {reply.text[:160]}")
                    continue
                vectors = bay.embed_batch(provider, SAMPLES)
                if reference is None:
                    reference = (name, vectors)
                    print(f"{name} embed: ok (reference)")
                    continue
                low = min(cosine(a, b) for a, b in zip(reference[1], vectors))
                same = low >= MIN_COSINE
                failed = failed or not same
                print(
                    f"{name} embed: {'ok' if same else 'DIFFERENT VECTORS'} "
                    f"(lowest cosine vs {reference[0]}: {low:.4f})"
                )
            except (BayError, json.JSONDecodeError) as exc:
                failed = True
                code = exc.code if isinstance(exc, BayError) else "not_json"
                print(f"{name} {role}: FAILED ({code})")
    return 1 if failed else 0


def main() -> int:
    """Parse arguments and run one command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help="estimate cost and time of a bulk load")
    p.add_argument("--books", type=int, required=True)
    p.add_argument("--pages", type=int, default=250, help="pages per book")
    p.add_argument("--figures", type=int, default=40, help="figures per book")
    p.add_argument("--workers", type=int, default=2, help="parallel ingests")
    p.add_argument("--page-tokens", type=int, default=900)
    p.add_argument("--chunk-tokens", type=int, default=300)
    p.add_argument("--batch", type=int, default=32, help="RAG_EMBED_BATCH")
    p.add_argument("--calls-per-doc", type=int, default=50)
    p.add_argument("--caption-in", type=int, default=1500)
    p.add_argument("--caption-out", type=int, default=800)
    p.add_argument("--embed-seconds", type=float, default=2.0)
    p.add_argument("--chat-seconds", type=float, default=8.0)
    p.set_defaults(run=plan)
    p = sub.add_parser("probe", help="test live providers (tiny paid calls)")
    p.add_argument("--providers", default="novita,hetzner")
    p.set_defaults(run=probe)
    p = sub.add_parser("usage", help="this month's spend per provider")
    p.set_defaults(run=lambda _a: print(json.dumps(bay.usage(), indent=2)) or 0)
    args = parser.parse_args()
    return int(args.run(args))


if __name__ == "__main__":
    sys.exit(main())
