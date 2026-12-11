"""Turn 6: agreement beyond luck (Cohen's kappa), and one table that compares any checker with a reference.

Plain agreement is how often two markers gave the same mark. With 20 answers of which 14 are right, a judge that says "pass" to every
answer already agrees 14 times out of 20 without reading one of them. Kappa takes that luck away:

    kappa = (agreement - luck) / (1 - luck)

Luck is the agreement that two markers would get by chance, given how often each of them says pass. In this project kappa is shown in points
out of 100, like the other scores of the judge check: 0 means no better than luck, 100 means the same marks every time, below 0 means worse
than luck. With 20 answers the number is rough: a change of two answers can move it by 10 points or more.

Everything here works on pairs (mark of A, mark of B), True for pass. A is the reference: your own marks, or the judge you trust more.
It needs no key, no network and no extra library.
"""

AIM_KAPPA = 60  # points out of 100: from here the judge is moderate to substantial beyond luck
WORDS = ((20, "slight"), (40, "fair"), (60, "moderate"), (80, "substantial"), (100, "almost perfect"))  # the bands of Landis and Koch


def clean(pairs):
    return [(bool(first), bool(second)) for first, second in pairs]


def tally(pairs):
    """(both pass, only A passes, only B passes, both fail)."""
    pairs = clean(pairs)
    both_pass = sum(1 for first, second in pairs if first and second)
    only_first = sum(1 for first, second in pairs if first and not second)
    only_second = sum(1 for first, second in pairs if second and not first)
    return both_pass, only_first, only_second, len(pairs) - both_pass - only_first - only_second


def luck(pairs):
    """The share of agreement that two markers would reach by chance (0 to 1), or None with no pairs."""
    pairs = clean(pairs)
    if not pairs:
        return None
    both_pass, only_first, only_second, both_fail = tally(pairs)
    n = len(pairs)
    return ((both_pass + only_first) * (both_pass + only_second) + (only_second + both_fail) * (only_first + both_fail)) / (n * n)


def cohen_kappa(pairs):
    """Kappa from -1 to 1. None when it cannot be told: no pairs, or both markers always say the same single thing."""
    pairs = clean(pairs)
    if not pairs:
        return None
    both_pass, _, _, both_fail = tally(pairs)
    chance = luck(pairs)
    if chance >= 1:
        return None
    return ((both_pass + both_fail) / len(pairs) - chance) / (1 - chance)


def points(value):
    """A share from 0 to 1 (or kappa from -1 to 1) as whole points out of 100. None stays None."""
    return None if value is None else round(100 * value)


def kappa_points(pairs):
    return points(cohen_kappa(pairs))


def luck_points(pairs):
    return points(luck(pairs))


def kappa_word(kappa):
    """Plain words for a kappa in points out of 100."""
    if kappa is None:
        return "cannot be told"
    if kappa < 0:
        return "worse than luck"
    if kappa == 0:
        return "no better than luck"
    return next(word for top, word in WORDS if kappa <= top)


def show(value):
    return "-" if value is None else str(value)


def share(top, bottom):
    return round(100 * top / bottom) if bottom else None


def compare(pairs):
    """Everything one checker says about itself next to a reference, in points out of 100.

    agreement: same mark as the reference. kappa: agreement beyond luck. luck: the agreement that luck alone would give.
    catch: the reference's fails that the checker also fails. false_alarm: the reference's passes that the checker fails.
    """
    pairs = clean(pairs)
    reference_fails = [(first, second) for first, second in pairs if not first]
    reference_passes = [(first, second) for first, second in pairs if first]
    return {
        "n": len(pairs),
        "agreement": share(sum(first == second for first, second in pairs), len(pairs)),
        "kappa": kappa_points(pairs),
        "luck": luck_points(pairs),
        "catch": share(sum(not second for _, second in reference_fails), len(reference_fails)),
        "false_alarm": share(sum(not second for _, second in reference_passes), len(reference_passes)),
        "reference_fails": len(reference_fails),
    }


def kappa_lines(named_pairs, aim=AIM_KAPPA):
    """The kappa block of the judge check. named_pairs: [(name, pairs)]. Returns the lines to print (empty when there is nothing to show)."""
    named_pairs = [(name, pairs) for name, pairs in named_pairs if pairs]
    if not named_pairs:
        return []
    lines = ["Beyond luck (kappa, out of 100: 0 means no better than guessing from how often the judge says pass):"]
    scored = []
    for name, pairs in named_pairs:
        kappa, chance = kappa_points(pairs), luck_points(pairs)
        lines.append(f"  {name:8} kappa {show(kappa):>4} ({kappa_word(kappa)}); luck alone would give agreement {show(chance)} out of 100")
        if kappa is not None:
            scored.append((kappa, name))
    best = max(scored) if scored else None
    if best and best[0] > 0:
        lines.append(f"Best beyond luck: {best[1]} (kappa {best[0]}). Aim: kappa {aim} or more. With 20 answers this number is rough.")
    else:
        lines.append(f"No judge is better than luck on these answers. Aim: kappa {aim} or more. With 20 answers this number is rough.")
    return lines


def noun(count, word):
    """The word as it is written for this count: noun(1, "answer") is answer, noun(3, "answer") is answers."""
    return word if count == 1 else word + "s"


def table_lines(title, checkers, reference="the reference"):
    """A table that compares checkers with a reference. checkers: [(name, pairs)] with pairs of (reference mark, checker mark)."""
    width = max([len("checker")] + [len(name) for name, _ in checkers])
    lines = [title, f"{'checker':{width}} {'n':>3} {'agreement':>10} {'kappa':>6} {'catch rate':>11} {'false alarm':>12}"]
    for name, pairs in checkers:
        stats = compare(pairs)
        lines.append(
            f"{name:{width}} {stats['n']:>3} {show(stats['agreement']):>10} {show(stats['kappa']):>6} {show(stats['catch']):>11} {show(stats['false_alarm']):>12}"
        )
    lines.append(
        f"(out of 100. agreement = same mark as {reference}; kappa = agreement beyond luck, 0 means no better than luck; "
        f"catch rate = fails of {reference} that the checker also fails; false alarm = passes of {reference} that the checker fails)"
    )
    return lines
