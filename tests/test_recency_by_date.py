# tests/test_recency_by_date.py
"""
Age as a fraction of a year, not a count of calendar years.

With years alone the recency term floors every paper's age at one, so last
week and last January score the same and a feed recomputed daily comes out
the same daily. A host that knows publication dates passes `candidate_ages`;
`recency_floor_years` is how new counts as new.

Three papers, equally near the reader, so only the age term orders them.
"""
import numpy as np
import pytest

from induct_rec.algorithm import rank_candidates

WEEK, SPRING, LAST_YEAR, OLD_FAR = 1, 2, 3, 4


def _feed(**over):
    user = np.array([1.0, 0.0, 0.0])
    near = np.array([0.8, 0.6, 0.0])
    far = np.array([0.5, 0.866, 0.0])
    feed = dict(
        user_vec=user, candidate_vecs=np.array([near, near, near, far]),
        candidate_ids=[WEEK, SPRING, LAST_YEAR, OLD_FAR],
        candidate_years=[2026, 2026, 2025, 2026],
        candidate_ages=[0.02, 0.6, 1.4, 0.02],
        scoring="recency", k=4,
    )
    feed.update(over)
    return feed


def _scores(**over):
    return dict(rank_candidates(**_feed(**over)))


def test_without_ages_this_week_and_last_spring_are_the_same_age():
    s = _scores(candidate_ages=None)
    # Ties are nudged apart to keep scores strictly decreasing; no more.
    assert s[WEEK] == pytest.approx(s[SPRING], rel=1e-6)


def test_the_default_floor_changes_nothing_for_a_paper_under_a_year_old():
    s = _scores()
    assert s[WEEK] == pytest.approx(s[SPRING], rel=1e-6)
    assert s[SPRING] > s[LAST_YEAR]


def test_a_lower_floor_tells_this_week_from_last_spring():
    s = _scores(recency_floor_years=0.25)
    assert s[WEEK] > s[SPRING] > s[LAST_YEAR]
    # 1 + 2*log1p(1/0.25) over 1 + 2*log1p(1/0.6)
    assert s[WEEK] / s[SPRING] == pytest.approx(4.2189 / 2.9617, rel=1e-3)


def test_the_floor_is_a_ceiling_on_the_preference():
    """Yesterday is not worth more than last month: both are under the floor."""
    s = _scores(candidate_ages=[0.003, 0.08, 1.4, 0.02], recency_floor_years=0.25)
    assert s[WEEK] == pytest.approx(s[SPRING], rel=1e-6)


def test_an_unknown_age_is_no_opinion():
    s = _scores(candidate_ages=[float("nan"), 0.6, 1.4, 0.02], recency_floor_years=0.25)
    assert s[WEEK] == pytest.approx(0.8, rel=1e-6)          # its cosine, untouched
    assert s[WEEK] < s[LAST_YEAR]


def test_a_date_in_the_future_is_new_not_an_error():
    s = _scores(candidate_ages=[-0.1, 0.6, 1.4, 0.02], recency_floor_years=0.25)
    assert s[WEEK] == pytest.approx(0.8 * 4.2189, rel=1e-3)


def test_being_new_cannot_get_a_paper_past_the_gate():
    out = rank_candidates(**_feed(recency_floor_years=0.25, min_similarity=0.6, k=3))
    assert OLD_FAR not in [i for i, _ in out]


def test_ages_work_with_no_years_at_all():
    s = _scores(candidate_years=None, recency_floor_years=0.25)
    assert s[WEEK] > s[SPRING] > s[LAST_YEAR]


def test_an_excluded_row_is_still_excluded():
    out = rank_candidates(**_feed(recency_floor_years=0.25,
                                  candidate_excluded=[True, False, False, False]))
    assert WEEK not in [i for i, _ in out]
