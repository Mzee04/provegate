import pytest

from provegate import GateRules, check, pair
from tests.helpers import case


def _cases_from_flags(current, candidate, family="held"):
    return [
        case(f"c{i}", family, cur, cand, split="heldout")
        for i, (cur, cand) in enumerate(zip(current, candidate))
    ]


def test_pair_counts():
    p = pair([True, False, False, True, False], [True, True, True, False, False])
    assert (p.n, p.wins, p.losses, p.current_pass, p.candidate_pass) == (5, 2, 1, 2, 3)
    assert p.gain_exact == "1/5"


def test_promote_needs_gain_significance_and_no_regression():
    good_current = [False] * 12 + [True] * 50
    good_candidate = [True] * 12 + [True] * 50
    flat = [True] * 30
    unseen = [
        case(f"u{i}", "never", True, True, split="unseen")
        for i in range(30)
    ]
    decision = check(_cases_from_flags(good_current, good_candidate) + unseen)
    assert decision.decision == "PROMOTE"

    small_current = [False] * 1 + [True] * 60
    small_candidate = [True] * 1 + [True] * 60
    decision = check(_cases_from_flags(small_current, small_candidate) + unseen)
    assert decision.decision == "INCONCLUSIVE"

    noisy_current = [False] * 3 + [True] * 2 + [True] * 10
    noisy_candidate = [True] * 3 + [False] * 2 + [True] * 10
    decision = check(_cases_from_flags(noisy_current, noisy_candidate) + unseen)
    assert decision.decision == "INCONCLUSIVE"
    assert any("McNemar" in r and "not under" in r for r in decision.reasons)

    worse_unseen = [
        case(f"u{i}", "never", True, i >= 4, split="unseen")
        for i in range(20)
    ]
    decision = check(_cases_from_flags(good_current, good_candidate) + worse_unseen)
    assert decision.decision == "REJECT"
    assert any("past the" in r for r in decision.reasons)


def test_significant_loss_is_reject():
    current = [True] * 40 + [False] * 10
    candidate = [False] * 20 + [True] * 20 + [False] * 10
    decision = check(_cases_from_flags(current, candidate))
    assert decision.decision == "REJECT"
    assert decision.heldout.losses > decision.heldout.wins
    assert any("lost more" in r for r in decision.reasons)


def test_nonsignificant_loss_is_inconclusive():
    current = [True] * 20
    candidate = [True] * 18 + [False] * 2
    decision = check(_cases_from_flags(current, candidate))
    assert decision.decision == "INCONCLUSIVE"
    assert decision.heldout.losses == 2
    assert decision.heldout.wins == 0


def test_ties_are_inconclusive():
    current = [True, False, True, False, True, False]
    candidate = [False, True, False, True, False, True]
    decision = check(_cases_from_flags(current, candidate))
    assert decision.heldout.wins == decision.heldout.losses == 3
    assert decision.heldout.p_value == 1.0
    assert decision.decision == "INCONCLUSIVE"


def test_zero_disagreements_are_inconclusive():
    flags = [True, False, True, True, False]
    decision = check(_cases_from_flags(flags, flags))
    assert decision.heldout.wins == 0
    assert decision.heldout.losses == 0
    assert decision.heldout.p_exact == "1"
    assert decision.decision == "INCONCLUSIVE"
    assert any("0 disagreements" in r for r in decision.reasons)


def test_tiny_sample_cannot_promote():
    decision = check(_cases_from_flags([False], [True]))
    assert decision.heldout.n == 1
    assert decision.heldout.wins == 1
    assert decision.decision == "INCONCLUSIVE"


def test_all_pass_is_inconclusive():
    flags = [True] * 25
    decision = check(_cases_from_flags(flags, flags))
    assert decision.heldout.current_pass == 25
    assert decision.heldout.candidate_pass == 25
    assert decision.decision == "INCONCLUSIVE"


def test_all_fail_is_inconclusive():
    flags = [False] * 12
    decision = check(_cases_from_flags(flags, flags))
    assert decision.decision == "INCONCLUSIVE"


def test_families_missing_blocks_promote():
    current = [False] * 12 + [True] * 50
    candidate = [True] * 12 + [True] * 50
    decision = check(
        _cases_from_flags(current, candidate),
        never_trained_families=["distinct_products", "busiest_weekday"],
    )
    assert decision.decision == "INCONCLUSIVE"
    assert decision.missing_never_trained_families == ["distinct_products", "busiest_weekday"]
    assert any("missing from the results" in r for r in decision.reasons)


def test_one_missing_never_trained_family_is_reported():
    rows = _cases_from_flags([False] * 12 + [True] * 50, [True] * 12 + [True] * 50)
    rows += [case(f"u{i}", "distinct_products", True, True, split="unseen") for i in range(10)]
    decision = check(rows, never_trained_families=["distinct_products", "busiest_weekday"])
    assert "busiest_weekday" in decision.missing_never_trained_families
    assert decision.decision != "PROMOTE"


def test_never_trained_family_names_split_the_cases():
    rows = [
        case("h1", "seen", False, True),
        case("h2", "seen", True, True),
        case("u1", "never", True, True),
    ]
    # tiny sample: still useful to check the split
    decision = check(rows, never_trained_families=["never"])
    assert decision.heldout.n == 2
    assert decision.unseen is not None and decision.unseen.n == 1


def test_missing_family_field_is_an_error():
    with pytest.raises(Exception, match="missing family"):
        check([{"case_id": "a", "current_passed": True, "candidate_passed": True}])


def test_duplicate_case_ids_are_an_error():
    rows = [
        case("same", "f", True, True),
        case("same", "f", True, False),
    ]
    with pytest.raises(Exception, match="duplicate"):
        check(rows)


def test_empty_results_are_an_error():
    with pytest.raises(Exception, match="no cases"):
        check([])


def test_only_unseen_cases_are_an_error():
    with pytest.raises(Exception, match="no held-out"):
        check([case("u1", "never", True, True, split="unseen")])


def test_reasons_use_exact_counts_not_rounded_percents():
    # Pairing with 12 wins and 44 losses: current 57/94, candidate 25/94.
    rows = []
    # 13 current-only passes that stay passes? Let's construct explicitly.
    # 13 both pass, 44 current pass candidate fail, 12 current fail candidate pass, 25 both fail
    # current pass = 13+44 = 57; candidate pass = 13+12 = 25; n = 13+44+12+25 = 94
    i = 0
    for _ in range(13):
        rows.append(case(f"c{i}", "held", True, True)); i += 1
    for _ in range(44):
        rows.append(case(f"c{i}", "held", True, False)); i += 1
    for _ in range(12):
        rows.append(case(f"c{i}", "held", False, True)); i += 1
    for _ in range(25):
        rows.append(case(f"c{i}", "held", False, False)); i += 1
    decision = check(rows)
    text = " ".join(decision.reasons)
    assert "25/94" in text and "57/94" in text
    assert "-32/94" in text
    assert "2.09e-05" not in text
    assert "34.0%" not in text
    assert "p = 0.00002" in text
    assert "376078819397" not in text
    assert decision.heldout.p_value == pytest.approx(2.0876568218419767e-05)
    assert decision.heldout.p_exact == "376078819397/18014398509481984"


def test_custom_drop_limit():
    current = [False] * 12 + [True] * 50
    candidate = [True] * 12 + [True] * 50
    unseen = [case(f"u{i}", "never", True, i >= 5, split="unseen") for i in range(100)]
    # drop 5/100 = 0.05, which is not past the default 0.05 limit, and n is
    # large enough that the 3-case noise allowance is smaller than 5/100
    decision = check(
        _cases_from_flags(current, candidate) + unseen,
        rules=GateRules(unseen_margin=0.05),
    )
    assert decision.decision == "PROMOTE"
    decision = check(
        _cases_from_flags(current, candidate) + unseen,
        rules=GateRules(unseen_margin=0.04),
    )
    assert decision.decision == "REJECT"


def test_report_is_markdown_with_decision():
    decision = check(_cases_from_flags([True, False], [True, True]))
    assert decision.report.startswith("# provegate decision:")
    assert decision.decision in decision.report
    assert "Wilson" in decision.report
