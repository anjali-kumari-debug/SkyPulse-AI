"""Entry point for ``skypulse`` and ``python -m skypulse``."""

import argparse
import asyncio
import sys

import uvicorn
from pydantic import ValidationError

from skypulse.app import create_app
from skypulse.cli import listen, run_instruction, voice
from skypulse.config import Settings
from skypulse.log import configure_logging
from skypulse.providers.registry import UnknownProviderError


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="skypulse", description="SkyPulse AI")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("serve", help="start the health and control server (default)")
    run = commands.add_parser("run", help="carry out one typed instruction")
    run.add_argument("instruction")
    run.add_argument("--mode", choices=["sequential", "concurrent"], help="how to do it")
    talk = commands.add_parser("voice", help="carry out spoken instructions (concurrent mode)")
    talk.set_defaults(mode="concurrent")
    for command in (run, talk):
        command.add_argument("--live", action="store_true", help="perform actions (default: no)")
        command.add_argument("--app", choices=["mock", "testapp"], help="where to act")
        command.add_argument("--model", choices=["mock", "gemini"], help="which model to use")
        command.add_argument("--headless", action="store_true", help="hide the test app window")
        command.add_argument("--trace", metavar="FILE", help="append timings to a JSONL file")
    hear = commands.add_parser("listen", help="show live speech recognition; performs nothing")
    hear.add_argument("--seconds", type=float, help="stop after this long")
    hear.add_argument(
        "--mock", action="store_true", help="use configured providers, mock by default"
    )
    return parser.parse_args(argv)


def _serve(settings: Settings) -> None:
    app = create_app(settings)
    # log_config=None sends Uvicorn's logs through our formatter.
    uvicorn.run(app, host=settings.host, port=settings.port, log_config=None)


def main(argv: list[str] | None = None) -> None:
    args = _parse(argv)
    try:
        settings = Settings()
        configure_logging(settings.log_level, settings.log_format)
        if args.command == "run":
            sys.exit(asyncio.run(run_instruction(args)))
        if args.command == "voice":
            sys.exit(asyncio.run(voice(args)))
        if args.command == "listen":
            sys.exit(asyncio.run(listen(args)))
        _serve(settings)
    except ValidationError as error:
        # Print locations and reasons only: the rejected input could be a misplaced key.
        for item in error.errors():
            field = ".".join(map(str, item["loc"]))
            print(f"Invalid setting {field}: {item['msg']}", file=sys.stderr)
        sys.exit(2)
    except UnknownProviderError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
