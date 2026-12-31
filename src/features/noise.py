import random


def add_typo(word):
    if len(word) < 3:
        return word

    idx = random.randint(0, len(word) - 2)
    chars = list(word)
    chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
    return "".join(chars)


def add_noise(text, allow_label_flipping=False):
    """Apply synthetic perturbation to text.

    Audit fix: inserting a random "not" flips the true sentiment of many
    examples while leaving `true_label` unchanged, which corrupted ~59% of
    the failure labels in `base_dataset.csv`. Therefore, label-preserving
    perturbations are used by default; pass `allow_label_flipping=True`
    only if you intentionally want legacy behavior.
    """
    words = text.split()
    if len(words) == 0:
        return text

    noise_types = ["uppercase", "repeat", "exclaim", "typo"]
    if allow_label_flipping:
        noise_types.append("negation")

    noise_type = random.choice(noise_types)

    if noise_type == "uppercase":
        idx = random.randint(0, len(words) - 1)
        words[idx] = words[idx].upper()

    elif noise_type == "repeat":
        idx = random.randint(0, len(words) - 1)
        words[idx] = words[idx] + words[idx][-1] * 3

    elif noise_type == "exclaim":
        return text + "!!!"

    elif noise_type == "typo":
        idx = random.randint(0, len(words) - 1)
        words[idx] = add_typo(words[idx])

    elif noise_type == "negation":
        idx = random.randint(0, len(words))
        words.insert(idx, "not")

    return " ".join(words)
