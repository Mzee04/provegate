"""Human-readable Markdown reports. Numbers are shown as exact counts."""

from __future__ import annotations

from .types import Decision, FamilyStats, PairedStats, threshold_str


def _ci(bounds: tuple[float, float]) -> str:
    return f"[{bounds[0]!r}, {bounds[1]!r}]"


def _paired_block(title: str, stats: PairedStats) -> list[str]:
    return [
        f"## {title}",
        "",
        f"- Cases: {stats.n}",
        f"- Current passed: {stats.current_pass}/{stats.n}",
        f"- Candidate passed: {stats.candidate_pass}/{stats.n}",
        f"- Gain: {stats.candidate_pass}/{stats.n} - {stats.current_pass}/{stats.n} = {stats.gain_exact}",
        f"- Disagreements: {stats.disagreements} (candidate wins {stats.wins}, current wins {stats.losses})",
        f"- McNemar exact two-sided p: {stats.p_exact} ({stats.p_value!r})",
        f"- Current Wilson 95% interval: {_ci(stats.current_ci)}",
        f"- Candidate Wilson 95% interval: {_ci(stats.candidate_ci)}",
        "",
    ]


def _family_table(rows: list[FamilyStats]) -> list[str]:
    lines = [
        "## Per family",
        "",
        "| Family | Split | Current | Candidate | Wins | Losses | Delta |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row.family} | {row.split} | {row.current_pass}/{row.n} | "
            f"{row.candidate_pass}/{row.n} | {row.wins} | {row.losses} | {row.delta_exact} |"
        )
    lines.append("")
    return lines


def render_report(decision: Decision) -> str:
    lines = [
        f"# provegate decision: {decision.decision}",
        "",
        f"Current: `{decision.current_name}`  ",
        f"Candidate: `{decision.candidate_name}`  ",
        f"Cases: {decision.n_cases}",
        "",
        "## Reasons",
        "",
    ]
    for reason in decision.reasons:
        lines.append(f"- {reason}")
    lines.append("")
    lines.extend(_paired_block("Held-out cases", decision.heldout))
    if decision.unseen is None:
        lines.extend([
            "## Never-trained families",
            "",
            "- No never-trained cases were provided, so that check was not run.",
            "",
        ])
    else:
        lines.extend(_paired_block("Never-trained families", decision.unseen))
    if decision.missing_never_trained_families:
        missing = ", ".join(decision.missing_never_trained_families)
        lines.extend([
            f"- Requested never-trained families missing from the results: {missing}",
            "",
        ])
    if decision.per_family:
        lines.extend(_family_table(decision.per_family))
    rules = decision.rules
    lines.extend([
        "## Rules",
        "",
        f"- McNemar alpha: {threshold_str(rules.alpha_fraction())}",
        f"- Minimum held-out gain: {threshold_str(rules.min_gain_fraction())}",
        f"- Never-trained drop limit: {threshold_str(rules.unseen_margin_fraction())}",
        "",
    ])
    return "\n".join(lines)
