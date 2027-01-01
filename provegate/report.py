"""Human-readable Markdown reports. Numbers are shown as exact counts."""

from __future__ import annotations

from .types import Decision, FamilyStats, PairedStats, format_p_value, threshold_str


def _ci(bounds: tuple[float, float]) -> str:
    return f"[{bounds[0]:.3f}, {bounds[1]:.3f}]"


def _paired_block(title: str, stats: PairedStats) -> list[str]:
    return [
        f"## {title}",
        "",
        f"- Cases: {stats.n}" + (f" ({stats.errored} errored)" if stats.errored else ""),
        f"- Current passed: {stats.current_pass}/{stats.n}",
        f"- Candidate passed: {stats.candidate_pass}/{stats.n}",
        f"- Gain: {stats.candidate_pass}/{stats.n} - {stats.current_pass}/{stats.n} = {stats.gain_exact}",
        f"- Disagreements: {stats.disagreements} (candidate wins {stats.wins}, current wins {stats.losses})",
        f"- McNemar exact two-sided p = {format_p_value(stats.p_value)}",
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
        f"Cases: {decision.n_cases}"
        + (f" ({decision.n_errored} errored)" if decision.n_errored else ""),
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
    if decision.family_floor_failures:
        failed = ", ".join(decision.family_floor_failures)
        lines.extend([
            "## Per-family floor",
            "",
            f"- Families past the drop limit: {failed}",
            "",
        ])
    if decision.control_regressions:
        lines.extend([
            "## Never-trained control regressions",
            "",
        ])
        for row in decision.control_regressions:
            lines.append(
                f"- {row['family']}: {row['candidate_pass']}/{row['n']} vs "
                f"{row['current_pass']}/{row['n']} (drop {row['drop_exact']})"
            )
        lines.append("")
    summary = decision.failure_summary
    if summary:
        lines.extend([
            "## Failure reasons",
            "",
            f"- Candidate never ran: {summary['candidate_never_ran']}",
            f"- Candidate wrong rows: {summary['candidate_wrong_rows']}",
            f"- Candidate unknown: {summary['candidate_unknown']}",
            f"- Current never ran: {summary['current_never_ran']}",
            f"- Current wrong rows: {summary['current_wrong_rows']}",
            f"- Current unknown: {summary['current_unknown']}",
            "",
        ])
    diagnostics = decision.diagnostics or {}
    collapsed = diagnostics.get("collapsed_families") or []
    inverted = diagnostics.get("inverted_policies") or []
    if collapsed or inverted:
        lines.extend(["## Collapse diagnostics", ""])
        if collapsed:
            lines.append(f"- Collapsed families: {', '.join(collapsed)}")
        if inverted:
            lines.append(f"- Same-wrong-answer / inverted policy: {', '.join(inverted)}")
        for note in diagnostics.get("notes") or []:
            if "collapsed" in note or "wrong answer" in note or "never-trained" in note:
                lines.append(f"- {note}")
        lines.append("")
    rules = decision.rules
    lines.extend([
        "## Rules",
        "",
        f"- McNemar alpha: {threshold_str(rules.alpha_fraction())}",
        f"- Minimum held-out gain: {threshold_str(rules.min_gain_fraction())}",
        f"- Never-trained drop limit: {threshold_str(rules.unseen_margin_fraction())}",
        f"- Never-trained noise allowance: {rules.unseen_noise_cases} cases",
        f"- Per-family drop limit: {threshold_str(rules.family_margin_fraction())}",
        f"- Minimum family size for a veto: {rules.min_family_size}",
        f"- Maximum errored share: {threshold_str(rules.max_error_rate_fraction())}",
        f"- Alpha looks: {rules.max_looks}",
    ])
    if decision.attempt is not None:
        lines.append(f"- Attempt: {decision.attempt}")
    if decision.alpha_used is not None:
        lines.append(f"- Alpha used: {format_p_value(decision.alpha_used)}")
    if decision.exam_id:
        lines.append(f"- Exam id: {decision.exam_id}")
    lines.append("")
    return "\n".join(lines)
