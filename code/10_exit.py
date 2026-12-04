"""10_exit.py: merger PLUS product exit (professor's optional extension).

For a random sample of overlap markets, take the merged firm's lowest-markup products, one at a time:
  1. simulate the merger without exit (prices re-solved with merged ownership),
  2. remove one product of the merged firm (modeled as a prohibitively high marginal cost, so its share is ~0),
     re-solve all remaining prices,
  3. compare the merged firm's VARIABLE profit (sum of (p - mc) * quantity) and average-consumer surplus.
Exit is 'profitable' if the merged firm's profit rises (before counting any saved fixed cost of serving the route).
Run:  python code/10_exit.py --model rc --acquirer NK --target F9 --n-products 40
"""
import argparse
import numpy as np
import pandas as pd
import pyblp

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="rc", choices=["rc", "logit"])
ap.add_argument("--acquirer", default="NK")
ap.add_argument("--target", default="F9")
ap.add_argument("--n-products", type=int, default=40, help="how many low-markup products to test, one at a time")
ap.add_argument("--markup-quantile", type=float, default=0.25, help="candidates = merged-firm products below this markup quantile")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
pyblp.options.verbose = False

res = pyblp.read_pickle(f"output/results_{args.model}.pickle")
pr = res.problem.products
market = np.asarray(pr.market_ids).flatten().astype(str)
firm = np.asarray(pr.firm_ids).flatten().astype(str)
price = np.asarray(pr.prices).flatten()
costs = res.compute_costs()
markup = (price - costs.flatten()) / price
msize = pd.read_csv("data/clean/pyblp_sample.csv", usecols=["market_ids", "market_size"]).drop_duplicates("market_ids") \
          .set_index("market_ids")["market_size"]
merged = np.where(firm == args.target, args.acquirer, firm)
M = [args.acquirer, args.target]
BIG = 1000.0          # marginal cost (in $100 units) that pushes a product out of the market

cand = np.where(np.isin(firm, M))[0]
cand = np.array([i for i in cand if {args.acquirer, args.target} <= set(firm[market == market[i]])])
cut = np.quantile(markup[cand], args.markup_quantile)
cand = cand[markup[cand] <= cut]
rs = np.random.default_rng(args.seed)
cand = rs.permutation(cand)[: args.n_products]
print(f"Testing exit of {len(cand)} low-markup products of {args.acquirer}/{args.target} (markup <= {cut:.2f}), one at a time")

rows = []
for i in cand:
    t = market[i]; idx = np.where(market == t)[0]; j = int(np.where(idx == i)[0][0])
    own = np.isin(firm[idx], M); ms = float(msize[t])
    try:
        p0 = np.asarray(res.compute_prices(firm_ids=merged[idx].reshape(-1, 1), costs=costs[idx], market_id=t)).flatten()
        s0 = np.asarray(res.compute_shares(market_id=t, prices=p0.reshape(-1, 1))).flatten()
        c1 = costs[idx].copy(); c1[j] = BIG
        p1 = np.asarray(res.compute_prices(firm_ids=merged[idx].reshape(-1, 1), costs=c1, market_id=t)).flatten()
        s1 = np.asarray(res.compute_shares(market_id=t, prices=p1.reshape(-1, 1))).flatten()
        cs0 = float(np.squeeze(res.compute_consumer_surpluses(prices=p0.reshape(-1, 1), market_id=t)))
        cs1 = float(np.squeeze(res.compute_consumer_surpluses(prices=p1.reshape(-1, 1), market_id=t)))
    except Exception as e:
        print("skip", t, type(e).__name__); continue
    keep = own.copy(); keep[j] = False
    c = costs[idx].flatten()
    pi0 = ((p0 - c) * s0 * ms * 100)[own].sum()          # merged firm variable profit, $ per quarter in this market
    pi1 = ((p1 - c) * s1 * ms * 100)[keep].sum()
    rows.append({"market": t, "exiting_firm": firm[i], "markup": markup[i], "share_after_exit": s1[j] / max(s0[j], 1e-12),
                 "profit_merger_only": pi0, "profit_merger_plus_exit": pi1, "d_profit": pi1 - pi0,
                 "exit_profitable": pi1 > pi0, "d_CS_per_consumer_usd": (cs1 - cs0) * 100,
                 "rival_price_change_pct": float(np.mean(p1[~own] / p0[~own] - 1)) if (~own).any() else np.nan})
out = pd.DataFrame(rows)
out.to_csv(f"output/merger_exit_{args.model}.csv", index=False)
print(out.round(3).to_string(index=False))
print(f"\nExit raised the merged firm's variable profit in {out['exit_profitable'].mean():.0%} of {len(out)} cases; "
      f"mean change {out['d_profit'].mean():,.0f} dollars per quarter (before fixed-cost savings)")
print(f"Average-consumer surplus change from exit (on top of the merger): mean {out['d_CS_per_consumer_usd'].mean():.3f} dollars")
