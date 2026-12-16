# INFO: Lihat Wooldridge 2019
# Section 2.2
# Section 2.3
# Section 2.4 - Non-linearity


import wooldridge as woo
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

vote = woo.dataWoo("vote1")

reg = smf.ols(formula="voteA ~ shareA", data=vote)
res = reg.fit()
param = res.params
fitted = param.iloc[0] + param.iloc[1] * vote["shareA"]
uterm = vote["voteA"] - fitted
var_yhat = np.var(fitted)
var_y = np.var(vote["voteA"])
var_uhat = np.var(uterm)
n_1 = len(vote) - 1

print(f"Fitted values otomatis: \n{res.fittedvalues}\n\n")
print(f"Fitted values manual: \n{fitted}\n\n")
print(f"R-squared: {var_yhat/var_y}")
print(f"R2 lainnya: ({1 - (var_uhat * n_1)/(var_y * n_1)})\n\n")
print(f"SST ({var_y * n_1}), SSE ({var_yhat * n_1}), dan SSR({var_uhat * n_1})")

# INFO: Membuktikan property OLS
# Pertama: summa(u_hat) == 0 thus mean(u_hat) == 0
# Kedua: summa(x) * summa(u_hat) == 0 this cov(x, u_hat) == 0
# Ketiga: y_bar = beta_hat0 + beta_hat1 * x_bar

# NOTE: Pertama
print(
    f"Error term otomatis: \n{res.resid}\n dengan total: {np.sum(res.resid)} dan avg: {np.mean(res.resid)}\n"
)
print(
    f"Error term manual: \n{uterm}\n dengan total: {np.sum(uterm)} dan avg: {np.mean(uterm)}\n"
)

# NOTE: Kedua
print(
    f"Nilai {np.sum(vote['shareA']) * np.sum(uterm)} adalah == 0 dan covariance: {np.cov(vote['shareA'], uterm)}\n"
)

# NOTE: Ketiga
print(
    f"Hasil y_bar: {np.mean(vote['voteA'])} sama dengan {np.mean(param.iloc[0] + param.iloc[1] * vote['shareA'])}\n"
)

plt.plot("shareA", "voteA", data=vote, color="grey", marker="o", linestyle="")
plt.plot(vote["shareA"], res.fittedvalues, color="black", linestyle="-")
plt.ylabel("Vote A")
plt.xlabel("Share A")
plt.savefig("voting-share.png")
plt.show()
