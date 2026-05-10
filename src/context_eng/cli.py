"""CLI: interactive chat, server launcher, and document ingestion."""
from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import click
import uvicorn
from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from .orchestrator import ContextOrchestrator

load_dotenv()
console = Console()
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")


def _make_orch(db: str, api_key: Optional[str]) -> ContextOrchestrator:
    return ContextOrchestrator(
        db_path=db,
        api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
    )


@click.group()
@click.option("--verbose", "-v", is_flag=True)
def main(verbose: bool) -> None:
    """Context Engineering — four-layer context-aware AI assistant."""
    if verbose:
        logging.getLogger("context_eng").setLevel(logging.DEBUG)


@main.command()
@click.option("--db",      default=":memory:", show_default=True, envvar="CONTEXT_DB")
@click.option("--api-key", envvar="ANTHROPIC_API_KEY")
@click.option("--ingest",  multiple=True, type=click.Path(exists=True),
              help="Text files to ingest into the retrieval index before chatting.")
def chat(db: str, api_key: Optional[str], ingest: tuple[str, ...]) -> None:
    """Start an interactive chat with the context-aware assistant."""
    orch = _make_orch(db, api_key)

    for path in ingest:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        orch.ingest(Path(path).name, text, metadata={"source": path})
        console.print(f"[dim]Ingested {path} ({len(text)} chars)[/dim]")

    console.print(Panel.fit(
        "[bold]Context Engineering Assistant[/bold]\n"
        "[dim]Memory · Retrieval · Tools · State  •  type [bold]exit[/bold] to quit[/dim]",
        border_style="cyan",
    ))
    console.print()

    async def _loop() -> None:
        while True:
            try:
                user_input = console.input("[bold cyan]You >[/bold cyan] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]Goodbye![/dim]")
                break
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit", "q"}:
                console.print("[dim]Goodbye![/dim]")
                break

            with console.status("[dim]Thinking…[/dim]", spinner="dots"):
                reply = await orch.chat(user_input)

            console.print(Panel(Markdown(reply), border_style="green", padding=(0, 1)))
            console.print()

    asyncio.run(_loop())


@main.command()
@click.option("--host", default="0.0.0.0", show_default=True)
@click.option("--port", default=8000, show_default=True, type=int)
@click.option("--db",   default=":memory:", show_default=True, envvar="CONTEXT_DB")
def serve(host: str, port: int, db: str) -> None:
    """Start the FastAPI HTTP server."""
    os.environ["CONTEXT_DB"] = db
    console.print(f"[bold]Context Engineering API[/bold]  http://{host}:{port}")
    console.print(f"[dim]Docs → http://{host}:{port}/docs[/dim]")
    uvicorn.run("context_eng.api:app", host=host, port=port, reload=False)


@main.command()
@click.argument("files", nargs=-1, type=click.Path(exists=True), required=True)
@click.option("--db",      default=":memory:", show_default=True, envvar="CONTEXT_DB")
@click.option("--api-key", envvar="ANTHROPIC_API_KEY")
def ingest(files: tuple[str, ...], db: str, api_key: Optional[str]) -> None:
    """Ingest text files into the retrieval index, then exit."""
    orch = _make_orch(db, api_key)
    table = Table(show_header=True)
    table.add_column("File")
    table.add_column("Chars", justify="right")
    for path in files:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        orch.ingest(Path(path).name, text, metadata={"source": path})
        table.add_row(path, str(len(text)))
    console.print(table)
    console.print(f"[green]Ingested {len(files)} file(s).[/green]")


@main.command()
@click.option("--db",      default=":memory:", show_default=True, envvar="CONTEXT_DB")
@click.option("--api-key", envvar="ANTHROPIC_API_KEY")
def demo(db: str, api_key: Optional[str]) -> None:
    """Run a scripted demo showing all four layers in action."""
    orch = _make_orch(db, api_key)

    # Seed some knowledge
    orch.ingest("paris_facts", "Paris is the capital of France, known for the Eiffel Tower and the Louvre museum. Population ~2.1 million.")
    orch.ingest("math_facts",  "The Pythagorean theorem: a² + b² = c². Euler's number e ≈ 2.71828.")
    orch.ingest("ai_history",  "The transformer architecture was introduced in the 2017 paper 'Attention Is All You Need' by Vaswani et al.")

    turns = [
        "What is the capital of France and what is it known for?",
        "Calculate the hypotenuse of a right triangle with sides 3 and 4.",
        "Who introduced the transformer architecture and when?",
        "Remember that I prefer concise answers.",
        "What did I just ask you to remember?",
    ]

    async def _run() -> None:
        for msg in turns:
            console.rule(f"[bold cyan]Turn {turns.index(msg)+1}[/bold cyan]")
            console.print(f"[bold]You:[/bold] {msg}\n")
            with console.status("[dim]…[/dim]", spinner="dots"):
                reply = await orch.chat(msg)
            console.print(Panel(Markdown(reply), border_style="green"))
            console.print()

    asyncio.run(_run())
