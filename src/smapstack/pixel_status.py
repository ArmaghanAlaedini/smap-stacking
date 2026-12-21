"""Give every pixel of the cube one status per target, from the flag rules in study.yaml.

    status 0  use        the SMAP value is used as it is
    status 1  fill       no SMAP value is used; the models fill the pixel
    status 2  no_fill    no SMAP value is used; the pixel stays without a value

The targets are the TB maps of study.yaml (smap.targets), each with its own TB
quality flag (target_flags), so TB H and TB V can get different statuses.

Each pixel also gets the rule that decided its status. When several rules
match one pixel, the stricter status wins (no_fill over fill over use);
between rules with the same status, the one listed first wins. All flag bits
stay in the step 01 cube, so every condition of a pixel can still be read there.

Rules written in the code (they need no setting):
    no_pass   no observation time: SMAP did not see the pixel that day     -> fill
    no_tb     seen, but no TB value and no rule flag explains why           -> fill
    usable    TB present and none of the rule bits set                      -> use
Rules from study.yaml (flag_rules) match on bits of surface_flag (the place,
the same for every target) or of the target's own TB quality flag (the
measurement). A rule whose status is "use" applies only where TB is present;
a pixel without a value cannot be used and falls back to no_tb.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STATUS_CODES = {"use": 0, "fill": 1, "no_fill": 2}
STATUS_MEANINGS = ["use", "fill", "no_fill"]
BUILT_IN_RULES = ("no_pass", "no_tb", "usable")

# Short meaning of each bit, for the step 02 summary (user guide Tables A-2 to A-4).
TB_QUAL_BITS = {
    0: "quality not acceptable", 1: "beyond physical range", 2: "RFI detected",
    3: "RFI detected, not correctable", 4: "NEDT not acceptable", 5: "direct sun correction failed",
    6: "reflected sun correction failed", 7: "reflected moon correction failed",
    8: "direct galaxy correction failed", 9: "reflected galaxy correction failed",
    10: "atmosphere correction failed", 11: "Faraday rotation correction failed", 12: "null value",
    13: "water correction performed", 14: "TA minus filtered TA above threshold", 15: "RFI-contaminated",
}
SURFACE_BITS = {
    0: "static water above 0.05", 1: "radar water (same as bit 0)", 2: "coast nearby",
    3: "urban above 0.25", 4: "rain above 1 mm/h", 5: "snow above 0.05", 6: "permanent ice above 0.05",
    7: "frozen ground, radiometer", 8: "frozen ground, model", 9: "mountainous", 10: "dense vegetation",
    11: "nadir region",
}
RETRIEVAL_BITS = {0: "not recommended quality", 1: "retrieval skipped", 2: "retrieval failed",
                  3: "freeze/thaw retrieval failed"}


@dataclass(frozen=True)
class Rule:
    name: str
    status: str                       # use, fill or no_fill
    surface_bits: tuple[int, ...] = ()
    tb_bits: tuple[int, ...] = ()


def rules_from_settings(flag_rules: dict) -> list[Rule]:
    """All rules in deciding order: no_fill rules first, then fill, then use.

    Within one status, the rules of study.yaml come first, in the order they
    are written, then the built-in rules. So a pixel with no TB that is
    rain-flagged is recorded as rain_at_overpass, not as no_tb.
    """
    from_yaml = []
    for name, setting in flag_rules.items():
        status = setting.get("status")
        if status not in STATUS_CODES:
            raise ValueError(f"flag_rules.{name}: status must be use, fill or no_fill, not {status!r}")
        if name in BUILT_IN_RULES:
            raise ValueError(f"flag_rules.{name}: this name is used by a built-in rule")
        surface_bits = _bits(name, setting.get("surface_bits", []))
        tb_bits = _bits(name, setting.get("tb_bits", []))
        if bool(surface_bits) == bool(tb_bits):
            raise ValueError(f"flag_rules.{name}: give either surface_bits or tb_bits (one of the two)")
        from_yaml.append(Rule(name, status, surface_bits, tb_bits))

    def of(status):
        return [rule for rule in from_yaml if rule.status == status]

    return (of("no_fill")
            + of("fill")
            + [Rule("no_pass", "fill"), Rule("no_tb", "fill")]
            + of("use")
            + [Rule("usable", "use")])


def _bits(name: str, values) -> tuple[int, ...]:
    bits = tuple(int(b) for b in values)
    if any(not 0 <= b <= 15 for b in bits):
        raise ValueError(f"flag_rules.{name}: bits must be positions from 0 to 15")
    return bits


def has_bit(flags: np.ndarray, bit: int) -> np.ndarray:
    return (flags.astype(np.uint32) >> bit) & 1 == 1


def assign_status(observed: np.ndarray, has_tb: np.ndarray, tb_flag: np.ndarray, surface: np.ndarray,
                  rules: list[Rule], ignored_surface_bits: list[int],
                  ignored_tb_bits: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """status and rule index (position in rules) for every pixel, for one target.

    observed  pixel has an observation time
    has_tb    pixel has a value of the target
    tb_flag   the target's TB quality flag (only read where TB is present)
    surface   surface_flag (only read where observed)
    Raises ValueError if a pixel carries a surface or TB bit that no rule and
    no ignored list covers, so no condition is ever passed silently.
    """
    surface = np.where(observed, surface, 0)
    tb_flag = np.where(observed & has_tb, tb_flag, 0)
    _stop_on_unknown_bits("surface_flag", surface, observed,
                          {b for r in rules for b in r.surface_bits} | set(ignored_surface_bits))
    _stop_on_unknown_bits("TB quality flag", tb_flag, observed & has_tb,
                          {b for r in rules for b in r.tb_bits} | set(ignored_tb_bits))

    def bit_hit(rule: Rule) -> np.ndarray:
        hit = np.zeros(observed.shape, dtype=bool)
        for b in rule.surface_bits:
            hit |= has_bit(surface, b)
        for b in rule.tb_bits:
            hit |= has_bit(tb_flag, b)
        return hit & observed

    flagged = np.zeros(observed.shape, dtype=bool)
    for rule in rules:
        if rule.name not in BUILT_IN_RULES:
            flagged |= bit_hit(rule)

    def matches(rule: Rule) -> np.ndarray:
        if rule.name == "no_pass":
            return ~observed
        if rule.name == "no_tb":
            return observed & ~has_tb
        if rule.name == "usable":
            return observed & has_tb & ~flagged
        hit = bit_hit(rule)
        return hit & has_tb if rule.status == "use" else hit

    status = np.full(observed.shape, -1, dtype=np.int8)
    rule_index = np.full(observed.shape, -1, dtype=np.int8)
    for index, rule in enumerate(rules):
        take = matches(rule) & (status == -1)
        status[take] = STATUS_CODES[rule.status]
        rule_index[take] = index

    if (status == -1).any():
        raise ValueError(f"{int((status == -1).sum())} pixels matched no rule")
    return status, rule_index


def _stop_on_unknown_bits(flag_name: str, flags: np.ndarray, where: np.ndarray, known: set[int]) -> None:
    unknown = {b: int((where & has_bit(flags, b)).sum()) for b in range(16) if b not in known}
    unknown = {b: n for b, n in unknown.items() if n}
    if unknown:
        listing = ", ".join(f"bit {b} (value {2 ** b}): {n} pixels" for b, n in unknown.items())
        raise ValueError(f"{flag_name} bits with no rule: {listing}. Add a rule in study.yaml flag_rules "
                         "or list the bit as ignored.")
