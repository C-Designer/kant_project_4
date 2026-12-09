"""Choose distinct AI speakers for one human post or comment."""

import random
from collections.abc import Iterable


def select_reply_personas(
    event_id: str,
    available_personas: Iterable[str],
    *,
    is_new_post: bool = False,
    target_persona: str | None = None,
    existing_reply_personas: Iterable[str] = (),
) -> list[str]:
    """Pass only AI replies already attached directly to the target comment.

    Set is_new_post for a newly created post. Posts draw from all personas.
    Use stable internal persona IDs. Save the returned list with the event.
    """
    available = set(available_personas)
    if not available or not event_id:
        raise ValueError("An event ID and at least one available persona are required")

    participants = set(existing_reply_personas)
    if target_persona is not None:
        participants.add(target_persona)
    candidates = sorted(available if is_new_post else (participants & available) or available)
    rng = random.Random(event_id)
    limit = 8 if is_new_post else 2
    count = rng.randint(1, min(limit, len(candidates)))
    return rng.sample(candidates, count)
