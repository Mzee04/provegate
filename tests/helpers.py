def case(case_id, family, current, candidate, split=None):
    row = {
        "case_id": case_id,
        "family": family,
        "current_passed": current,
        "candidate_passed": candidate,
    }
    if split is not None:
        row["split"] = split
    return row


def heldout_block(n, current_pass, candidate_wins, family="qa"):
    """Build n held-out cases with a chosen current pass count and candidate wins.

    Remaining current failures stay failures unless they are candidate wins.
    Extra candidate losses are taken from current passes.
    """
    rows = []
    current_fail = n - current_pass
    if candidate_wins > current_fail:
        raise ValueError("not enough current failures for that many wins")
    # current passes that the candidate loses
    # We'll set candidate_pass separately in callers that need it.
    for i in range(n):
        rows.append(case(f"{family}-{i}", family, current=(i < current_pass), candidate=(i < current_pass)))
    # flip the last `candidate_wins` current-fail cases to candidate passes
    flipped = 0
    for row in rows:
        if not row["current_passed"] and flipped < candidate_wins:
            row["candidate_passed"] = True
            flipped += 1
    return rows
