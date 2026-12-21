"""Example data: a synthetic subscription panel and a reader for your own KKBox files.

``make_subscription_panel`` generates customers of a music-streaming subscription with the
structure of the KKBox churn data (plans, payments, cancellations and listening activity),
in strata of very different size, with a small group of *paying inactives* and planted
effects whose true values are returned with the data. It needs only NumPy and downloads
nothing, so it can be used in examples, tests and teaching.

``load_kkbox`` builds the same panel from the KKBox files of the WSDM 2018 Kaggle
competition that you have downloaded yourself. The package never includes, downloads or
redistributes those data; check the competition rules before publishing anything derived
from them.

Both return a ``SubscriptionPanel`` whose matrix ``x`` has the columns in
``FEATURES``:

=====================  ===========================================================
``tenure_months``      months since registration
``plan_days``          length of the current plan, in days
``list_price``         list price of the current plan
``paid_ratio``         amount paid divided by list price (1 = no discount)
``auto_renew``         1 if the plan renews automatically
``n_cancels``          cancellations so far
``active_days``        days with listening activity in the last 30 days
``hours_log``          ``log1p`` of hours listened in the last 30 days
``completed_share``    share of songs played to (almost) the end
``unique_songs_log``   ``log1p`` of distinct songs played in the last 30 days
=====================  ===========================================================
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field

import numpy as np

FEATURES: tuple[str, ...] = (
    "tenure_months",
    "plan_days",
    "list_price",
    "paid_ratio",
    "auto_renew",
    "n_cancels",
    "active_days",
    "hours_log",
    "completed_share",
    "unique_songs_log",
)

STRATA: tuple[str, ...] = ("monthly_auto", "monthly_manual", "long_plan")

PROFILES: tuple[str, ...] = ("heavy", "regular", "light", "loyal_long", "paying_inactive")


@dataclass
class SubscriptionPanel:
    """One row per customer at the cut-off date.

    Attributes
    ----------
    x : ndarray of shape (n, 10)
        Features, in the order of ``feature_names``.
    feature_names : tuple of str
        Names of the columns of ``x`` (see ``FEATURES``).
    stratum : ndarray of str, shape (n,)
        Type of plan: ``"monthly_auto"``, ``"monthly_manual"`` or ``"long_plan"``.
    churn : ndarray of int, shape (n,)
        1 if the customer leaves (does not renew within 30 days of expiry), 0 if not, -1
        if unknown.
    discount : ndarray of int, shape (n,)
        1 if the customer paid less than the list price for the current plan.
    is_rare : ndarray of bool, shape (n,)
        Paying inactives: automatic renewal, paying, and almost no listening in the last
        30 days. A small group with a high hidden risk of leaving.
    is_novel : ndarray of bool, shape (n,)
        Rows of a profile that is absent from the rest of the panel (synthetic data only,
        see ``n_novel``).
    profile : ndarray of str or None
        True latent profile of each customer (synthetic data only).
    discount_effect : dict or None
        True effect of a discount on the log-odds of leaving, per profile (synthetic data
        only).
    source : str
        ``"synthetic"`` or ``"kkbox"``.
    """

    x: np.ndarray
    feature_names: tuple[str, ...]
    stratum: np.ndarray
    churn: np.ndarray
    discount: np.ndarray
    is_rare: np.ndarray
    is_novel: np.ndarray
    profile: np.ndarray | None = None
    discount_effect: dict | None = None
    source: str = "synthetic"
    ids: np.ndarray | None = field(default=None, repr=False)

    def __len__(self) -> int:
        return self.x.shape[0]

    def to_frame(self):
        """The panel as a pandas DataFrame (requires pandas).

        Returns
        -------
        pandas.DataFrame
            One column per feature plus ``stratum``, ``churn``, ``discount``, ``is_rare``,
            ``is_novel`` and, for synthetic data, ``profile``.
        """
        import pandas as pd

        df = pd.DataFrame(self.x, columns=list(self.feature_names))
        df["stratum"] = self.stratum
        df["churn"] = self.churn
        df["discount"] = self.discount
        df["is_rare"] = self.is_rare
        df["is_novel"] = self.is_novel
        if self.profile is not None:
            df["profile"] = self.profile
        if self.ids is not None:
            df.index = pd.Index(self.ids, name="msno")
        return df


@dataclass
class SubscriptionParams:
    """Parameters of the synthetic panel, one value per profile in ``PROFILES`` order.

    The defaults are illustrative values with a plausible structure for a music
    subscription (overall churn of about 7 %, about 2 % paying inactives). They are not
    estimated from the KKBox data; aggregated parameters estimated from those data can be
    passed here instead.

    Attributes
    ----------
    share : tuple of float
        Proportion of customers in each profile.
    p_active : tuple of float
        Mean probability of listening on a given day.
    hours_per_day : tuple of float
        Mean hours listened per active day.
    completed : tuple of float
        Mean share of songs played to the end.
    songs_per_day : tuple of float
        Mean distinct songs per active day.
    tenure_mean : tuple of float
        Mean months since registration.
    cancel_rate : tuple of float
        Mean number of past cancellations.
    p_long_plan, p_manual : tuple of float
        Probability of a long plan, and of a monthly plan without automatic renewal.
    p_discount : float
        Probability of a discount on the current plan.
    churn_logit : tuple of float
        Log-odds of leaving without discount, for a customer with the median tenure.
    discount_effect : tuple of float
        Change in the log-odds of leaving when there is a discount (negative = it retains).
    tenure_effect : float
        Change in the log-odds per unit of ``log(tenure_months)`` above its median.
    """

    share: tuple = (0.30, 0.35, 0.20, 0.13, 0.02)
    p_active: tuple = (0.85, 0.55, 0.20, 0.55, 0.01)
    hours_per_day: tuple = (2.5, 1.2, 0.6, 1.2, 0.2)
    completed: tuple = (0.80, 0.70, 0.55, 0.75, 0.40)
    songs_per_day: tuple = (40.0, 20.0, 10.0, 20.0, 3.0)
    tenure_mean: tuple = (20.0, 14.0, 8.0, 30.0, 18.0)
    cancel_rate: tuple = (0.1, 0.2, 0.5, 0.05, 0.1)
    p_long_plan: tuple = (0.03, 0.03, 0.02, 0.95, 0.0)
    p_manual: tuple = (0.12, 0.18, 0.30, 0.0, 0.02)
    p_discount: float = 0.15
    churn_logit: tuple = (-3.5, -2.8, -1.6, -3.2, -0.4)
    discount_effect: tuple = (-0.1, -0.4, -0.8, -0.2, -1.2)
    tenure_effect: float = -0.4


def _check_params(params: SubscriptionParams) -> None:
    k = len(PROFILES)
    for name in ("share", "p_active", "hours_per_day", "completed", "songs_per_day",
                 "tenure_mean", "cancel_rate", "p_long_plan", "p_manual", "churn_logit",
                 "discount_effect"):
        if len(getattr(params, name)) != k:
            raise ValueError(f"params.{name} must have {k} values, one per profile")
    if not np.isclose(sum(params.share), 1.0):
        raise ValueError("params.share must sum to 1")


def make_subscription_panel(
    n: int = 5000,
    seed: int | None = 0,
    n_novel: int = 0,
    params: SubscriptionParams | None = None,
) -> SubscriptionPanel:
    """Synthetic subscription panel with planted, known effects.

    Customers belong to five latent profiles (``PROFILES``): heavy, regular and light
    listeners, loyal customers on long plans, and a rare group of paying inactives. The
    type of plan (``stratum``) depends on the profile, so the strata have very different
    sizes. Whether a customer leaves follows a logistic model whose coefficients, including
    a discount effect that differs by profile, are returned in ``discount_effect``.

    Parameters
    ----------
    n : int, default=5000
        Number of customers (excluding the novel ones).
    seed : int or None, default=0
        Seed of the random number generator.
    n_novel : int, default=0
        Extra customers of a profile absent from the others (accounts that play music
        around the clock and skip almost every song, as a shared account or a bot would),
        flagged in ``is_novel``. Useful to test the detection of profiles
        a fitted map has not seen.
    params : SubscriptionParams, optional
        Parameters of the generator; ``SubscriptionParams()`` by default.

    Returns
    -------
    SubscriptionPanel

    Raises
    ------
    ValueError
        If ``n`` is smaller than 10 or the parameters are inconsistent.

    Examples
    --------
    >>> from bayessom.datasets import make_subscription_panel
    >>> panel = make_subscription_panel(n=2000, seed=1)
    >>> panel.x.shape
    (2000, 10)
    >>> sorted(set(panel.stratum.tolist()))
    ['long_plan', 'monthly_auto', 'monthly_manual']
    >>> bool(0.0 < panel.is_rare.mean() < 0.05)
    True
    >>> panel.discount_effect["light"]
    -0.8
    """
    if n < 10:
        raise ValueError("n must be at least 10")
    params = params or SubscriptionParams()
    _check_params(params)
    rng = np.random.default_rng(seed)

    def arr(name):
        return np.asarray(getattr(params, name), dtype=float)

    z = rng.choice(len(PROFILES), size=n, p=arr("share"))

    # type of plan
    u = rng.random(n)
    long_plan = u < arr("p_long_plan")[z]
    manual = ~long_plan & (u < arr("p_long_plan")[z] + arr("p_manual")[z])
    stratum = np.where(long_plan, "long_plan", np.where(manual, "monthly_manual", "monthly_auto"))
    plan_days = np.where(long_plan, rng.choice([90, 180, 360, 410], size=n), 30).astype(float)
    monthly_price = rng.choice([99.0, 129.0, 149.0], size=n, p=[0.15, 0.25, 0.60])
    list_price = np.round(monthly_price * plan_days / 30 * np.where(long_plan, 0.85, 1.0))
    auto_renew = np.where(long_plan, rng.random(n) < 0.3, ~manual).astype(float)

    # payment
    discount = rng.random(n) < params.p_discount
    paid_ratio = np.where(discount, rng.uniform(0.5, 0.9, n), 1.0)
    paid_ratio = np.where(discount & (rng.random(n) < 0.1), 0.0, paid_ratio)  # free trials

    tenure = rng.gamma(2.0, arr("tenure_mean")[z] / 2.0) + 1.0
    n_cancels = rng.poisson(arr("cancel_rate")[z]).astype(float)

    # listening in the last 30 days
    p_day = rng.beta(8 * arr("p_active")[z] + 0.1, 8 * (1 - arr("p_active")[z]) + 0.1)
    active_days = rng.binomial(30, p_day).astype(float)
    hours = active_days * rng.gamma(4.0, arr("hours_per_day")[z] / 4.0)
    completed = rng.beta(20 * arr("completed")[z], 20 * (1 - arr("completed")[z]))
    completed = np.where(active_days > 0, completed, 0.0)  # no plays, no completed share
    songs = active_days * rng.gamma(4.0, arr("songs_per_day")[z] / 4.0)

    # leaving
    log_tenure = np.log(tenure)
    logit = (arr("churn_logit")[z] + arr("discount_effect")[z] * discount
             + params.tenure_effect * (log_tenure - np.median(log_tenure)))
    churn = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)

    x = np.column_stack([tenure, plan_days, list_price, paid_ratio, auto_renew, n_cancels,
                         active_days, np.log1p(hours), completed, np.log1p(songs)])
    profile = np.asarray(PROFILES, dtype=object)[z]
    is_rare = profile == "paying_inactive"
    is_novel = np.zeros(n, dtype=bool)

    if n_novel > 0:
        m = n_novel
        xn = np.column_stack([
            rng.gamma(2.0, 3.0, m) + 1.0,              # recent accounts
            np.full(m, 30.0),                           # monthly plan
            np.full(m, 149.0),
            np.ones(m),                                 # no discount
            np.ones(m),                                 # auto renew
            np.zeros(m),                                # no cancellations
            np.full(m, 30.0),                           # active every day
            np.log1p(30 * rng.uniform(16.0, 22.0, m)),  # 16-22 h a day
            rng.beta(2, 18, m),                         # songs skipped almost always
            np.log1p(30 * rng.uniform(250.0, 400.0, m)),  # very many distinct songs
        ])
        x = np.vstack([x, xn])
        stratum = np.r_[stratum, np.full(m, "monthly_auto")]
        churn = np.r_[churn, (rng.random(m) < 0.05).astype(int)]
        discount = np.r_[discount, np.zeros(m, dtype=bool)]
        profile = np.r_[profile, np.full(m, "round_the_clock", dtype=object)]
        is_rare = np.r_[is_rare, np.zeros(m, dtype=bool)]
        is_novel = np.r_[is_novel, np.ones(m, dtype=bool)]

    return SubscriptionPanel(
        x=x,
        feature_names=FEATURES,
        stratum=stratum.astype(str),
        churn=churn,
        discount=discount.astype(int),
        is_rare=is_rare,
        is_novel=is_novel,
        profile=profile.astype(str),
        discount_effect=dict(zip(PROFILES, params.discount_effect, strict=True)),
        source="synthetic",
    )


def _ymd(series):
    import pandas as pd

    return pd.to_datetime(series.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")


def load_kkbox(
    path: str | pathlib.Path,
    cutoff: str = "2017-03-01",
    labels: str | None = "train_v2.csv",
    user_logs: bool = True,
    chunksize: int = 2_000_000,
) -> SubscriptionPanel:
    """Build the subscription panel from your own copy of the KKBox churn data.

    Reads the CSV files of the WSDM 2018 KKBox churn competition from ``path``:
    ``members_v3.csv``, ``transactions.csv`` and ``transactions_v2.csv`` (if present),
    ``user_logs.csv`` and ``user_logs_v2.csv`` (if present and ``user_logs=True``), and the
    label file. Only events before ``cutoff`` are used. Requires pandas.

    The package does not include or download these files: download them from Kaggle after
    accepting the competition rules.

    Parameters
    ----------
    path : str or pathlib.Path
        Folder with the CSV files.
    cutoff : str, default="2017-03-01"
        Cut-off date; features use only events strictly before it. The default matches
        the March 2017 labels of ``train_v2.csv``.
    labels : str or None, default="train_v2.csv"
        Label file (``msno``, ``is_churn``). Its customers form the panel. With ``None``,
        the panel has every customer with a transaction before ``cutoff`` and ``churn`` is
        -1.
    user_logs : bool, default=True
        Read the listening logs (the largest files). With ``False`` the activity columns
        are 0.
    chunksize : int, default=2_000_000
        Rows read at a time from the listening logs.

    Returns
    -------
    SubscriptionPanel
        With ``source="kkbox"``, ``ids`` holding ``msno``, no ``profile`` and no
        ``discount_effect``. Customers with no transaction before ``cutoff`` are dropped.

    Raises
    ------
    FileNotFoundError
        If a required file is missing.
    """
    import pandas as pd

    path = pathlib.Path(path)
    cut = pd.Timestamp(cutoff)
    start = cut - pd.Timedelta(days=30)

    def need(name):
        f = path / name
        if not f.exists():
            raise FileNotFoundError(f"{f} not found: download the KKBox files from Kaggle")
        return f

    tx_files = [need("transactions.csv")]
    if (path / "transactions_v2.csv").exists():
        tx_files.append(path / "transactions_v2.csv")
    tx = pd.concat([pd.read_csv(f) for f in tx_files], ignore_index=True)
    tx["transaction_date"] = _ymd(tx["transaction_date"])
    tx = tx[tx["transaction_date"] < cut]

    if labels is not None:
        lab = pd.read_csv(need(labels)).drop_duplicates("msno").set_index("msno")["is_churn"]
        ids = lab.index
    else:
        lab = None
        ids = pd.Index(tx["msno"].unique(), name="msno")
    tx = tx[tx["msno"].isin(ids)]

    tx = tx.sort_values(["msno", "transaction_date"], kind="stable")
    last = tx.groupby("msno").tail(1).set_index("msno")
    n_cancels = tx.groupby("msno")["is_cancel"].sum()
    ids = ids.intersection(last.index)
    last = last.loc[ids]

    members = pd.read_csv(need("members_v3.csv"), usecols=["msno", "registration_init_time"])
    members = members.drop_duplicates("msno").set_index("msno").reindex(ids)
    reg = _ymd(members["registration_init_time"])
    tenure = ((cut - reg).dt.days / 30.44).clip(lower=0).fillna(0.0)

    list_price = last["plan_list_price"].astype(float)
    paid = last["actual_amount_paid"].astype(float)
    paid_ratio = np.where(list_price > 0, (paid / list_price.where(list_price > 0)).clip(0, 1), 1.0)
    plan_days = last["payment_plan_days"].astype(float)
    auto_renew = last["is_auto_renew"].astype(float)

    act = pd.DataFrame(0.0, index=ids,
                       columns=["active_days", "secs", "num_100", "num_all", "num_unq"])
    if user_logs:
        log_files = [need("user_logs.csv")]
        if (path / "user_logs_v2.csv").exists():
            log_files.append(path / "user_logs_v2.csv")
        cols = ["msno", "date", "num_25", "num_50", "num_75", "num_985", "num_100",
                "num_unq", "total_secs"]
        parts = []
        idset = set(ids)
        for f in log_files:
            for chunk in pd.read_csv(f, usecols=cols, chunksize=chunksize):
                chunk = chunk[chunk["msno"].isin(idset)]
                chunk["date"] = _ymd(chunk["date"])
                chunk = chunk[(chunk["date"] >= start) & (chunk["date"] < cut)]
                if chunk.empty:
                    continue
                chunk = chunk.assign(
                    secs=chunk["total_secs"].clip(0, 86_400),
                    num_all=chunk[["num_25", "num_50", "num_75", "num_985", "num_100"]].sum(axis=1),
                )
                parts.append(chunk.groupby("msno").agg(
                    active_days=("date", "nunique"), secs=("secs", "sum"),
                    num_100=("num_100", "sum"), num_all=("num_all", "sum"),
                    num_unq=("num_unq", "sum")))
        if parts:
            agg = pd.concat(parts).groupby(level=0).sum()
            act.loc[agg.index.intersection(ids)] = agg.loc[agg.index.intersection(ids)].values

    completed = np.where(act["num_all"] > 0, act["num_100"] / act["num_all"].where(act["num_all"] > 0), 0.0)
    x = np.column_stack([
        tenure.to_numpy(float),
        plan_days.to_numpy(float),
        list_price.to_numpy(float),
        np.asarray(paid_ratio, float),
        auto_renew.to_numpy(float),
        n_cancels.reindex(ids).fillna(0).to_numpy(float),
        act["active_days"].clip(upper=30).to_numpy(float),
        np.log1p(act["secs"].to_numpy(float) / 3600.0),
        np.asarray(completed, float),
        np.log1p(act["num_unq"].to_numpy(float)),
    ])
    long_plan = plan_days.to_numpy() > 31
    stratum = np.where(long_plan, "long_plan",
                       np.where(auto_renew.to_numpy() > 0, "monthly_auto", "monthly_manual"))
    discount = (paid < list_price).to_numpy().astype(int)
    is_rare = (auto_renew.to_numpy() > 0) & (np.asarray(paid_ratio) > 0) & (x[:, 6] == 0)
    churn = lab.reindex(ids).to_numpy(int) if lab is not None else np.full(len(ids), -1)

    return SubscriptionPanel(
        x=x,
        feature_names=FEATURES,
        stratum=stratum.astype(str),
        churn=churn,
        discount=discount,
        is_rare=is_rare,
        is_novel=np.zeros(len(ids), dtype=bool),
        profile=None,
        discount_effect=None,
        source="kkbox",
        ids=np.asarray(ids),
    )
