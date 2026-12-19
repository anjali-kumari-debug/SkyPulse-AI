"""What a cancelled request costs the next one, with HTTP/1.1 and HTTP/2.

    uv run python -m benchmarks.connection --env-file .env [--idle 90]

Uses Groq's free list-models request, so no model runs and nothing is billed. Compare the
differences only: a list-models request has its own server time.
"""

import argparse
import asyncio
from pathlib import Path
from time import perf_counter

import httpx2
import numpy as np
from dotenv import dotenv_values

from skypulse.providers.groq import BASE_URL


async def timed(client: httpx2.AsyncClient) -> float:
    started = perf_counter()
    (await client.get("models")).raise_for_status()
    return (perf_counter() - started) * 1000


async def cancelled(client: httpx2.AsyncClient) -> None:
    """Abandon a request while waiting for its answer, as a correction does."""
    request = asyncio.create_task(client.get("models"))
    await asyncio.sleep(0.05)
    request.cancel()
    await asyncio.gather(request, return_exceptions=True)


async def main(args: argparse.Namespace) -> None:
    key = dotenv_values(args.env_file, interpolate=False)["GROQ_API_KEY"]
    headers = {"Authorization": f"Bearer {key}"}
    results: dict[str, list[float]] = {}
    for _ in range(args.rounds):
        for http2 in (False, True):
            name = "HTTP/2" if http2 else "HTTP/1.1"
            limits = httpx2.Limits(keepalive_expiry=300)
            async with httpx2.AsyncClient(
                base_url=BASE_URL, headers=headers, http2=http2, limits=limits
            ) as client:
                await timed(client)
                results.setdefault(f"{name} reused", []).append(await timed(client))
                await cancelled(client)
                results.setdefault(f"{name} after a cancelled request", []).append(
                    await timed(client)
                )
                if args.idle:
                    await asyncio.sleep(args.idle)
                    results.setdefault(f"{name} after {args.idle:g} s idle", []).append(
                        await timed(client)
                    )
    for name, times in results.items():
        p50, p95 = np.percentile(times, [50, 95])
        print(f"{name:<40} n {len(times):>3}   median {p50:5.0f} ms   p95 {p95:5.0f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--idle", type=float, default=0)
    asyncio.run(main(parser.parse_args()))
