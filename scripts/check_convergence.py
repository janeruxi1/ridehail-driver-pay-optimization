"""Convergence check for the hierarchical pay-to-accept model of notebook 05, with more chains.

Notebook 05 fits the model with 2 chains (PyMC warns that R-hat needs at least 4 to be reliable). This
script refits the same model on the same 40,000-trip subsample with 4 chains and writes the
diagnostics, and how far the posterior means moved, to ``reports/metrics/05c_convergence.json``.

It writes nothing else: ``accept_posterior.npz`` and ``05_pay_to_accept.json``, which notebooks 06
and 07 and the reported numbers depend on, stay as they are.

    python scripts/check_convergence.py            # about 15-20 minutes (2 chains at a time)
    python scripts/check_convergence.py --chains 6
"""
from __future__ import annotations

import argparse
import platform
import time

import arviz as az
import numpy as np

from ridepay import accept, data, features, simulate
from ridepay.records import metrics_dir, read_metrics, write_metrics

HYPER = ["mu_beta", "sigma_beta", "mu_alpha", "sigma_alpha"]


def subsample():
    """The notebook 05 subsample, rebuilt with the notebook's own code and seeds."""
    source = data.source()
    fast = source != "real"
    con = data.connect()
    all_months = data.months()
    months = [m for m in all_months if "2024-07" <= m <= "2024-12"] or all_months[:6]
    test_months = months[-4:]
    trips, info = features.trip_frame(months, con)
    feats = simulate.difficulty_features(trips, info)
    cluster_wait = (con.sql("""SELECT zone, SUM(wait_sum_sec)/SUM(wait_n)/60 AS w FROM zone_hour GROUP BY 1 ORDER BY 1""").df()
                    .set_index("zone")["w"].groupby(info["cluster_name"]).mean().to_dict())
    truth = simulate.make_truth(trips, feats, cluster_wait)
    sim = simulate.simulate(trips, feats, truth, test_months)
    obsd = sim.assign(deadhead=feats["deadhead"], cluster=sim["cluster_name"].astype("category").cat.codes,
                      is_airport=sim["is_airport"].astype(int), shared_request=sim["shared_request"].astype(int))
    segments = sorted(truth.beta)
    seg_index = {s: i for i, s in enumerate(segments)}
    fitdf = obsd.join(feats[["short", "tight"]])
    fitdf["seg"] = [seg_index[(c, b)] for c, b in zip(fitdf["cluster_name"], fitdf["band"])]
    rng = np.random.default_rng(3)
    sub = fitdf.iloc[rng.choice(len(fitdf), size=min(8_000 if fast else 40_000, len(fitdf)), replace=False)]
    return source, fast, months, segments, sub


def main(chains: int) -> None:
    source, fast, months, segments, sub = subsample()
    draws, tune = (200, 300) if fast else (1000, 1000)
    t0 = time.time()
    _, idata = accept.fit_hierarchical(sub, segments, draws=draws, tune=tune, chains=chains)
    seconds = round(time.time() - t0)
    summ = az.summary(idata, var_names=HYPER + ["beta", "alpha", "gamma"], round_to=4)
    worst = summ["r_hat"].idxmax()
    diag = {"chains": chains, "draws_per_chain": draws, "tune": tune, "max_rhat": float(summ["r_hat"].max()),
            "max_rhat_parameter": worst, "min_ess_bulk": float(summ["ess_bulk"].min()),
            "min_ess_tail": float(summ["ess_tail"].min()), "divergences": int(idata.sample_stats["diverging"].sum()),
            "parameters_rhat_above_1.01": int((summ["r_hat"] > 1.01).sum()), "parameters": int(len(summ)),
            "seconds": seconds}
    record = {"months": months, "n_fit": int(len(sub)), "four_chain": diag, "machine": platform.platform()}
    try:   # compare with the 2-chain fit the notebook recorded (hyperparameters only are stored)
        old = read_metrics("05_pay_to_accept", metrics_dir(source))
        hyper_old = old["hierarchical"]["hyper"]
        shifts = {k: {"two_chain_mean": v["mean"], "four_chain_mean": float(summ.loc[k, "mean"]),
                      "shift_in_posterior_sd": float((summ.loc[k, "mean"] - v["mean"]) / summ.loc[k, "sd"])}
                  for k, v in hyper_old.items() if k in summ.index}
        record["two_chain"] = old["hierarchical"]["diagnostics"]
        record["hyper_shift"] = shifts
        record["max_abs_shift_in_sd"] = max(abs(s["shift_in_posterior_sd"]) for s in shifts.values())
    except (FileNotFoundError, KeyError):
        pass
    out = write_metrics("05c_convergence", record, source)
    print({k: v for k, v in diag.items()})
    if "max_abs_shift_in_sd" in record:
        print(f"largest hyperparameter shift vs the 2-chain fit: {record['max_abs_shift_in_sd']:.3f} posterior sd")
    print(f"written to {out}")


if __name__ == "__main__":    # guard needed on Windows: PyMC starts worker processes
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", type=int, default=4)
    main(ap.parse_args().chains)
