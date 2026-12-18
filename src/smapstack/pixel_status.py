"""Give every pixel of the cube one status, from the flag rules in study.yaml.

    status 0  use        the SMAP value is used as it is
    status 1  fill       no SMAP value is used; the models fill the pixel
    status 2  no_fill    no SMAP value is used; the pixel stays without a value

Each pixel also gets the rule that decided its status. When several rules
match one pixel, the stricter status wins (no_fill over fill over use);
between rules with the same status, the one listed first wins. All flag bits
stay in the step 01 cube, so every condition of a pixel can still be read there.

Rules written in the code (they need no setting):
    no_pass                no observation time: SMAP did not see the pixel that day  -> fill
    no_retrieval           seen, but no soil moisture and no rule flag explains why  -> fill
    not_recommended_other  soil moisture present, quality bit 0 set, no rule flag    -> fill
    recommended            soil moisture present, quality bit 0 not set, no rule flag -> use
Rules from study.yaml (flag_rules) match on surface_flag bits. A rule whose
status is "use" applies only where soil moisture is present; a pixel
without a value cannot be used and falls back to no_retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STATUS_CODES = {"use": 0, "fill": 1, "no_fill": 2}
STATUS_MEANINGS = ["use", "fill", "no_fill"]
NOT_RECOMMENDED_BIT = 0          # retrieval_qual_flag bit 0: "does not have recommended quality"


@dataclass(frozen=True)
class Rule:
    name: str
    status: str                   # use, fill or no_fill
    surface_bits: tuple[int, ...] = ()


def rules_from_settings(flag_rules: dict) -> list[Rule]:
    """All rules in deciding order: no_fill rules first, then fill, then use.

    Within one status, the rules of study.yaml come first, in the order they
    are written, then the built-in rules. So a skipped retrieval that is
    rain-flagged is recorded as rain_at_overpass, not as no_retrieval.
    """
    from_yaml = []
    for name, setting in flag_rules.items():
        status = setting.get("status")
        if status not in STATUS_CODES:
            raise ValueError(f"flag_rules.{name}: status must be use, fill or no_fill, not {status!r}")
        bits = tuple(int(b) for b in setting.get("surface_bits", []))
        if not bits or any(not 0 <= b <= 15 for b in bits):
            raise ValueError(f"flag_rules.{name}: surface_bits must list bit positions from 0 to 15")
        if name in ("no_pass", "no_retrieval", "not_recommended_other", "recommended"):
            raise ValueError(f"flag_rules.{name}: this name is used by a built-in rule")
        from_yaml.append(Rule(name, status, bits))

    def of(status):
        return [rule for rule in from_yaml if rule.status == status]

    return (of("no_fill")
            + of("fill")
            + [Rule("no_pass", "fill"), Rule("no_retrieval", "fill"), Rule("not_recommended_other", "fill")]
            + of("use")
            + [Rule("recommended", "use")])


def has_bit(flags: np.ndarray, bit: int) -> np.ndarray:
    return (flags.astype(np.uint32) >> bit) & 1 == 1


def assign_status(observed: np.ndarray, has_sm: np.ndarray, qual: np.ndarray, surface: np.ndarray,
                  rules: list[Rule], ignored_bits: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """status and rule index (position in rules) for every pixel.

    observed  pixel has an observation time
    has_sm    pixel has a soil moisture value
    qual, surface   flag numbers (only read where observed)
    Raises ValueError if an observed pixel carries a surface bit that no rule
    and no ignored_bits entry covers, so no condition is ever passed silently.
    """
    rule_bits = {b for rule in rules for b in rule.surface_bits}
    known = rule_bits | set(ignored_bits)
    surface = np.where(observed, surface, 0)
    unknown = {b: int((observed & has_bit(surface, b)).sum()) for b in range(16) if b not in known}
    unknown = {b: n for b, n in unknown.items() if n}
    if unknown:
        listing = ", ".join(f"bit {b} (value {2 ** b}): {n} pixels" for b, n in unknown.items())
        raise ValueError(f"surface_flag bits with no rule: {listing}. Add a rule in study.yaml flag_rules.")

    any_rule_bit = np.zeros(observed.shape, dtype=bool)
    for b in rule_bits:
        any_rule_bit |= has_bit(surface, b)
    not_recommended = observed & has_bit(np.where(observed, qual, 0), NOT_RECOMMENDED_BIT)

    def matches(rule: Rule) -> np.ndarray:
        if rule.name == "no_pass":
            return ~observed
        if rule.name == "no_retrieval":
            return observed & ~has_sm
        if rule.name == "not_recommended_other":
            return observed & has_sm & not_recommended & ~any_rule_bit
        if rule.name == "recommended":
            return observed & has_sm & ~not_recommended & ~any_rule_bit
        hit = np.zeros(observed.shape, dtype=bool)
        for b in rule.surface_bits:
            hit |= has_bit(surface, b)
        hit &= observed
        return hit & has_sm if rule.status == "use" else hit

    status = np.full(observed.shape, -1, dtype=np.int8)
    rule_index = np.full(observed.shape, -1, dtype=np.int8)
    for index, rule in enumerate(rules):
        take = matches(rule) & (status == -1)
        status[take] = STATUS_CODES[rule.status]
        rule_index[take] = index

    if (status == -1).any():
        raise ValueError(f"{int((status == -1).sum())} pixels matched no rule")
    return status, rule_index
