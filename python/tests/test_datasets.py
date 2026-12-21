"""Tests of bayessom.datasets: synthetic panel and KKBox reader (on made-up files)."""

import numpy as np
import pytest

from bayessom.datasets import (
    FEATURES,
    PROFILES,
    SubscriptionParams,
    load_kkbox,
    make_subscription_panel,
)


def test_shapes_and_columns():
    panel = make_subscription_panel(n=3000, seed=0, n_novel=25)
    assert panel.x.shape == (3025, len(FEATURES))
    assert panel.feature_names == FEATURES
    for name in ("stratum", "churn", "discount", "is_rare", "is_novel", "profile"):
        assert getattr(panel, name).shape == (3025,)
    assert panel.is_novel.sum() == 25
    assert set(panel.stratum) == {"monthly_auto", "monthly_manual", "long_plan"}
    assert np.isfinite(panel.x).all()


def test_reproducible_with_seed():
    a = make_subscription_panel(n=500, seed=3)
    b = make_subscription_panel(n=500, seed=3)
    c = make_subscription_panel(n=500, seed=4)
    assert np.array_equal(a.x, b.x) and np.array_equal(a.churn, b.churn)
    assert not np.array_equal(a.x, c.x)


def test_planted_structure():
    panel = make_subscription_panel(n=30_000, seed=1)
    params = SubscriptionParams()
    # strata of very different size, small rare group
    share = {s: (panel.stratum == s).mean() for s in set(panel.stratum)}
    assert share["monthly_auto"] > 0.6 and share["long_plan"] < 0.2
    assert 0.015 < panel.is_rare.mean() < 0.025
    # paying inactives: automatic renewal and (almost) no listening
    col = {c: i for i, c in enumerate(FEATURES)}
    rare = panel.is_rare
    assert panel.x[rare, col["active_days"]].mean() < 1.5
    assert panel.x[~rare, col["active_days"]].mean() > 10
    assert panel.x[rare, col["auto_renew"]].mean() > 0.9
    # churn: overall level and ordering by profile
    assert 0.05 < panel.churn.mean() < 0.11
    rate = {p: panel.churn[panel.profile == p].mean() for p in PROFILES}
    assert rate["paying_inactive"] > rate["light"] > rate["regular"] > rate["heavy"]
    # the discount effect is the planted one (within sampling error)
    light = panel.profile == "light"
    def logit(v):
        return np.log(v / (1 - v))
    observed = (logit(panel.churn[light & (panel.discount == 1)].mean())
                - logit(panel.churn[light & (panel.discount == 0)].mean()))
    assert panel.discount_effect["light"] == params.discount_effect[2]
    assert abs(observed - params.discount_effect[2]) < 0.35


def test_novel_profile_is_far():
    panel = make_subscription_panel(n=2000, seed=2, n_novel=30)
    col = FEATURES.index("hours_log")
    assert panel.x[panel.is_novel, col].min() > panel.x[~panel.is_novel, col].max()


def test_invalid_parameters():
    with pytest.raises(ValueError):
        make_subscription_panel(n=5)
    with pytest.raises(ValueError):
        make_subscription_panel(params=SubscriptionParams(share=(0.5, 0.5, 0.0, 0.0, 0.1)))
    with pytest.raises(ValueError):
        make_subscription_panel(params=SubscriptionParams(churn_logit=(0.0,)))


def test_to_frame():
    pd = pytest.importorskip("pandas")
    df = make_subscription_panel(n=200, seed=0).to_frame()
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns[: len(FEATURES)]) == list(FEATURES)
    assert {"stratum", "churn", "profile"} <= set(df.columns)


# ---------------------------------------------------------------- KKBox reader
# The files below are made up, with the column layout of the KKBox competition files.


def _write_kkbox(folder):
    pd = pytest.importorskip("pandas")
    pd.DataFrame({
        "msno": ["a", "b", "c", "d"],
        "city": [1, 1, 5, 13], "bd": [0, 25, 30, 0], "gender": [None, "male", "female", None],
        "registered_via": [7, 9, 3, 7],
        "registration_init_time": [20150101, 20160601, 20161201, 20140301],
    }).to_csv(folder / "members_v3.csv", index=False)
    pd.DataFrame({
        "msno": ["a", "a", "b", "c", "d", "d"],
        "payment_method_id": [41, 41, 40, 39, 41, 41],
        "payment_plan_days": [30, 30, 30, 410, 30, 30],
        "plan_list_price": [149, 149, 149, 1788, 99, 99],
        "actual_amount_paid": [149, 149, 99, 1788, 99, 99],
        "is_auto_renew": [1, 1, 0, 0, 1, 1],
        "transaction_date": [20170101, 20170201, 20170205, 20161230, 20170115, 20170310],
        "membership_expire_date": [20170201, 20170301, 20170305, 20180212, 20170215, 20170410],
        "is_cancel": [0, 0, 0, 0, 1, 0],
    }).to_csv(folder / "transactions.csv", index=False)
    pd.DataFrame({
        "msno": ["a", "a", "b", "a", "d"],
        "date": [20170210, 20170211, 20170220, 20170301, 20170101],
        "num_25": [1, 0, 5, 9, 1], "num_50": [0, 0, 1, 9, 0], "num_75": [0, 1, 0, 9, 0],
        "num_985": [0, 0, 0, 9, 0], "num_100": [9, 9, 4, 9, 2], "num_unq": [8, 7, 9, 30, 3],
        "total_secs": [2500.0, 2600.0, -5.0, 9000.0, 600.0],
    }).to_csv(folder / "user_logs.csv", index=False)
    pd.DataFrame({"msno": ["a", "b", "c", "d"], "is_churn": [0, 1, 0, 0]}).to_csv(
        folder / "train_v2.csv", index=False)


def test_load_kkbox(tmp_path):
    _write_kkbox(tmp_path)
    panel = load_kkbox(tmp_path, cutoff="2017-03-01")
    assert panel.source == "kkbox" and panel.profile is None
    assert list(panel.ids) == ["a", "b", "c", "d"]
    row = {m: panel.x[i] for i, m in enumerate(panel.ids)}
    col = {c: i for i, c in enumerate(FEATURES)}
    # last transaction before the cut-off
    assert row["a"][col["plan_days"]] == 30 and row["c"][col["plan_days"]] == 410
    assert row["d"][col["n_cancels"]] == 1          # the 2017-03-10 payment is after the cut
    assert row["b"][col["paid_ratio"]] == pytest.approx(99 / 149)
    assert list(panel.discount) == [0, 1, 0, 0]
    # listening in the 30 days before the cut-off; 2017-03-01 itself is excluded
    assert row["a"][col["active_days"]] == 2
    assert row["a"][col["hours_log"]] == pytest.approx(np.log1p(5100 / 3600))
    assert row["a"][col["completed_share"]] == pytest.approx(18 / 20)
    assert row["b"][col["hours_log"]] == 0.0        # negative seconds clipped to 0
    assert row["d"][col["active_days"]] == 0        # its only log is in January
    # strata and the derived rare flag
    assert list(panel.stratum) == ["monthly_auto", "monthly_manual", "long_plan", "monthly_auto"]
    assert list(panel.is_rare) == [False, False, False, True]
    assert list(panel.churn) == [0, 1, 0, 0]


def test_load_kkbox_without_logs_or_labels(tmp_path):
    _write_kkbox(tmp_path)
    panel = load_kkbox(tmp_path, labels=None, user_logs=False)
    assert set(panel.ids) == {"a", "b", "c", "d"}
    assert (panel.churn == -1).all()
    assert (panel.x[:, FEATURES.index("active_days")] == 0).all()


def test_load_kkbox_missing_files(tmp_path):
    pytest.importorskip("pandas")
    with pytest.raises(FileNotFoundError):
        load_kkbox(tmp_path)
