import pandas as pd

COLUMNS = ["text", "target"]
MIN_ROWS = 1000
MAX_TEXT_LENGTH = 10_000
TOXIC_SHARE = (0.04, 0.15)


# Every check of one split as (name, passed)
def checks(frame: pd.DataFrame) -> list[tuple[str, bool]]:
    if list(frame.columns) != COLUMNS:
        return [("columns", False)]

    text, target = frame["text"], frame["target"]
    is_text = text.map(lambda value: isinstance(value, str))
    lengths = text[is_text].str.len()
    share = target.mean()

    return [
        ("columns", True),
        ("min_rows", len(frame) >= MIN_ROWS),
        ("text_not_null", bool(text.notna().all())),
        ("text_is_string", bool(is_text.all())),
        ("text_not_empty", bool((text[is_text].str.strip() != "").all())),
        ("text_stripped", bool((text[is_text] == text[is_text].str.strip()).all())),
        ("text_max_length", bool((lengths <= MAX_TEXT_LENGTH).all())),
        ("text_unique", not text.duplicated().any()),
        ("target_not_null", bool(target.notna().all())),
        ("target_binary", set(target.dropna().unique()) <= {0, 1}),
        ("toxic_share", TOXIC_SHARE[0] <= share <= TOXIC_SHARE[1]),
    ]


# The same text on two sides lets the model be tested on what it was trained on
def shared_texts(splits: dict[str, pd.DataFrame]) -> list[tuple[str, bool]]:
    names = list(splits)
    return [
        (f"no_shared_text:{a}:{b}", not splits[a]["text"].isin(splits[b]["text"]).any())
        for i, a in enumerate(names)
        for b in names[i + 1 :]
    ]


def failed(splits: dict[str, pd.DataFrame]) -> list[str]:
    results = [(f"{name}:{check}", ok) for name, frame in splits.items() for check, ok in checks(frame)]
    return [name for name, ok in results + shared_texts(splits) if not ok]
