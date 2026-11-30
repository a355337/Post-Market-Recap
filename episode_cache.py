from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from datetime import date
from pathlib import Path

from news_sources import SourceItem

CACHE_FORMAT_VERSION = 1


def episode_cache_path(
    output_dir: Path, episode_date: date, market_session: str = "us"
) -> Path:
    if market_session not in ("us", "tw"):
        raise ValueError(f"Unknown market session: {market_session}")
    prefix = "美股財經Podcast" if market_session == "us" else "台股財經Podcast"
    return output_dir / f"{prefix}_{episode_date:%Y%m%d}_cache.json"


def write_episode_cache(
    cache_path: Path,
    transcript_sections: list[str],
    summary: str,
    spotify_description: str,
    cited_source_ids: set[str],
    all_sources: list[SourceItem],
    episode_number: int,
) -> None:
    payload = {
        "version": CACHE_FORMAT_VERSION,
        "transcript_sections": transcript_sections,
        "summary": summary,
        "spotify_description": spotify_description,
        "cited_source_ids": sorted(cited_source_ids),
        "all_sources": [asdict(source) for source in all_sources],
        "episode_number": episode_number,
    }
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache_path.parent,
            prefix=f".{cache_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as cache_file:
            temporary_path = Path(cache_file.name)
            json.dump(payload, cache_file, ensure_ascii=False)
            cache_file.write("\n")
        temporary_path.replace(cache_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_episode_cache(
    cache_path: Path,
) -> tuple[list[str], str, str, set[str], list[SourceItem], int]:
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Unable to read episode cache: {cache_path}.") from error

    if not isinstance(payload, dict) or payload.get("version") != CACHE_FORMAT_VERSION:
        raise RuntimeError(f"Episode cache has an unsupported format: {cache_path}.")
    transcript_sections = payload.get("transcript_sections")
    summary = payload.get("summary")
    spotify_description = payload.get("spotify_description")
    cited_source_ids = payload.get("cited_source_ids")
    cached_sources = payload.get("all_sources")
    episode_number = payload.get("episode_number")
    if (
        not isinstance(transcript_sections, list)
        or not transcript_sections
        or not all(isinstance(section, str) for section in transcript_sections)
        or not isinstance(summary, str)
        or not isinstance(spotify_description, str)
        or not isinstance(cited_source_ids, list)
        or not all(isinstance(source_id, str) for source_id in cited_source_ids)
        or not isinstance(cached_sources, list)
        or not all(
            isinstance(source, dict)
            and set(source)
            == {
                "source_id",
                "category",
                "source_name",
                "title",
                "url",
                "published",
                "summary",
            }
            and all(isinstance(value, str) for value in source.values())
            for source in cached_sources
        )
        or not isinstance(episode_number, int)
        or isinstance(episode_number, bool)
        or episode_number < 1
    ):
        raise RuntimeError(f"Episode cache is invalid: {cache_path}.")

    return (
        transcript_sections,
        summary,
        spotify_description,
        set(cited_source_ids),
        [SourceItem(**source) for source in cached_sources],
        episode_number,
    )
