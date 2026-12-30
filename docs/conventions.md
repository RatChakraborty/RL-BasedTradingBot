# Conventions

Every module passes plain NumPy arrays or pandas tables. If two pieces agree on this page they
fit together, whoever wrote them.

## Time and shapes

| Name | Shape | Meaning of row t |
| --- | --- | --- |
| prices | (T, N) | Close of bar t for N assets, oldest first, finite and above zero |
| features | (T, F) or (T, N, F) | Known at the close of t, computed from rows 0 to t only |
| weights | (T, N) | Chosen at the close of t, as a fraction of equity |
| asset returns | (T - 1, N) | `prices[t + 1] / prices[t] - 1`, earned by `weights[t]` |
| strategy returns | (T - 1,) | Change in equity from t to t + 1 after costs |

`weights[t]` earns the return from t to t + 1. Nobody shifts anything. The last row of weights
earns nothing. This assumes that an order can fill at the same close that produced the signal,
which is optimistic. To model a one-bar delay, move the weights down one row before the
backtest.

Negative weights are short positions. One minus the sum of the weights is cash.

## Costs

Costs are in basis points of the amount traded, given as one number, one per asset with shape
(N,) or a table with shape (T, N).

The amount traded at t is the distance between the new weights and the old ones after they
drifted with prices:

```
held[t]   = weights[t-1] * (1 + r[t-1]) / (1 + sum(weights[t-1] * r[t-1]))
cost[t]   = sum(abs(weights[t] - held[t]) * cost_bps[t]) / 10000
equity[t+1] = equity[t] * (1 - cost[t]) * (1 + sum(weights[t] * r[t]))
```

Here `r[t]` is the vector of asset returns from t to t + 1 and `held[0]` is zero. The trade is
measured against equity before the fee. An environment and a backtest that both follow these
lines give the same equity for the same weights, and that is worth testing.

The formulas leave out interest on cash, borrowing fees on shorts, taxes and partial fills.

## Evaluation

1. Split by time. Fit scalers, bin edges and hyperparameters on training rows only.
2. Leave a gap between training and testing at least as long as the label horizon minus one.
3. Compare against buy and hold and equal weights, with the same costs.
4. Run several seeds and report the spread, not the best seed.
5. Count every configuration that was tried. The best of many needs a higher bar than one.
6. Look at the final test period once.

Before using market data, try the agent on two synthetic cases. On a random walk without drift
it should earn nothing before costs and lose money after them. On a series with a known
predictable part it should find that part. An agent that wins on the first has a leak or got
lucky, and an agent that loses on the second has a bug.
