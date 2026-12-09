"""Turn a raw bank-feed description into a stable payee name."""

FEED_WORDS = {"POS", "PURCHASE", "PREAUTH", "VISA", "DEBIT", "PAD", "RECURRING"}


def payee(text: str) -> str:
    """'POS PURCHASE GREENROOTS NURSERY #4821' and 'VISA DEBIT GREENROOTS NURSERY ****1180' both
    become 'GREENROOTS NURSERY'. Store numbers, card digits and the bank's own words are dropped."""
    kept = []
    for word in text.upper().split():
        word = word.strip(".,*#")
        if word and word not in FEED_WORDS and not any(ch.isdigit() for ch in word):
            kept.append(word)
    return " ".join(kept)
