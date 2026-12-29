# Research notes

These are short notes on papers worth reading before building an agent. The summaries come from
the abstracts, apart from the two papers marked with an asterisk where the relevant section was
read too. Results are the authors' claims and nobody has reproduced them here.

## Reinforcement learning for trading

- J. Moody and M. Saffell, "Learning to trade via direct reinforcement", IEEE Transactions on
  Neural Networks 12(4), 875-889, 2001. https://doi.org/10.1109/72.935097.
  Optimises the trading policy directly instead of learning a value function first. Uses
  risk-adjusted objectives such as the differential Sharpe ratio and includes trading costs.
- Z. Jiang, D. Xu and J. Liang, "A Deep Reinforcement Learning Framework for the Financial
  Portfolio Management Problem", 2017. https://arxiv.org/abs/1706.10059.
  The agent sets portfolio weights and has a memory of past weight vectors. The large returns
  come from 50-day cryptocurrency backtests, so read them with the next section in mind.
- Z. Zhang, S. Zohren and S. Roberts, "Deep Reinforcement Learning for Trading", 2019.
  https://arxiv.org/abs/1911.10107.
  Compares discrete and continuous actions on 50 futures contracts from 2011 to 2019 and scales
  rewards by volatility. The baseline is time series momentum.
- C. Watkins and P. Dayan, "Q-learning", Machine Learning 8, 279-292, 1992.
  https://doi.org/10.1007/BF00992698.
  Proves that tabular Q-learning converges if every action is sampled again and again in every
  state. The proof is for Markov problems, and a few price features are not a Markov state.

## Are the results real?

- P. Henderson et al., "Deep Reinforcement Learning that Matters", 2017.
  https://arxiv.org/abs/1709.06560.
  Randomness in the environment and in the methods makes reported deep RL results hard to
  interpret without significance tests and standard reporting.
- R. Agarwal et al., "Deep Reinforcement Learning at the Edge of the Statistical Precipice",
  2021. https://arxiv.org/abs/2108.13264.
  With a handful of runs, report intervals and the interquartile mean. Point estimates alone led
  to different conclusions in their case study.
- H. White, "A Reality Check for Data Snooping", Econometrica 68(5), 1097-1126, 2000.
  https://doi.org/10.1111/1468-0262.00152.
  Tests whether the best model from a search beats a benchmark once the search is accounted for.
- D. Bailey and M. Lopez de Prado, "The Deflated Sharpe Ratio"*, Journal of Portfolio Management
  40(5), 94-107, 2014. https://doi.org/10.3905/jpm.2014.40.5.094.
  Raises the bar for a Sharpe ratio by the number of strategies tried and corrects for skew and
  fat tails. In their example an annual Sharpe ratio of 2.5 over five years passes a 95% test
  after 46 trials and fails it after 100.
- D. Bailey, J. Borwein, M. Lopez de Prado and Q. Zhu, "The Probability of Backtest
  Overfitting", Journal of Computational Finance. https://doi.org/10.21314/JCF.2016.322.
  Estimates how often the best strategy in sample does badly out of sample, using many
  symmetric train and test splits.
- B. Gort et al., "Deep Reinforcement Learning for Cryptocurrency Trading: Practical Approach to
  Address Backtest Overfitting", 2022. https://arxiv.org/abs/2209.05559.
  Applies that idea to RL agents and rejects the ones that look overfitted.
- A. Lo, "The Statistics of Sharpe Ratios", Financial Analysts Journal 58(4), 36-52, 2002.
  https://doi.org/10.2469/faj.v58.n4.2453.
  Multiplying a monthly Sharpe ratio by the square root of 12 is wrong when returns are serially
  correlated. For some hedge funds the error was more than 65%.
- D. Politis and J. Romano, "The Stationary Bootstrap", Journal of the American Statistical
  Association 89(428), 1303-1313, 1994. https://doi.org/10.1080/01621459.1994.10476870.
  Resamples blocks of random length, which gives intervals for dependent data such as returns.

## Costs and baselines

- R. Almgren, C. Thum, E. Hauptmann and H. Li, "Direct Estimation of Equity Market Impact"*,
  2005. https://www.cis.upenn.edu/~mkearns/finread/costestim.pdf.
  Fits temporary impact on Citigroup's US trades. The exponent on trade rate is 0.600 with an
  error of 0.038, so they reject the usual square root.
- B. Toth et al., "Anomalous price impact and the critical nature of liquidity in financial
  markets", 2011. https://arxiv.org/abs/1105.1694.
  Gives a theory and more data in support of the square root. The two papers disagree, so treat
  the exponent as an assumption and test both.
- V. DeMiguel, L. Garlappi and R. Uppal, "Optimal Versus Naive Diversification", Review of
  Financial Studies 22(5), 1915-1953, 2009. https://doi.org/10.1093/rfs/hhm075.
  None of 14 optimised portfolio models consistently beat equal weights across seven datasets.
- T. Moskowitz, Y. H. Ooi and L. Pedersen, "Time series momentum", Journal of Financial Economics
  104(2), 228-250, 2012. https://doi.org/10.1016/j.jfineco.2011.11.003.
  Finds that returns persist for one to twelve months across 58 liquid instruments and partly
  reverse after that.

## Open questions for this project

- Which market and bar size? Daily bars need the fewest assumptions about fills.
- Should the agent choose weights directly or choose among a few fixed positions?
- What is the final test period, and who decides when to look at it?
- What result would make us drop an idea?
