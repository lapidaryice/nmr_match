from tqdm import tqdm


def create_progress(iterable=None, *, desc: str = "", total: int | None = None,
                    disable: bool = False, **kwargs):
    """Create a tqdm progress bar with sensible defaults."""
    return tqdm(
        iterable,
        desc=desc,
        total=total,
        disable=disable,
        unit="spec",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        **kwargs,
    )
