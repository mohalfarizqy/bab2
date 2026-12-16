import wooldridge as woo
import statsmodels.formula.api as smf
import numpy as np

wage1 = woo.dataWoo("wage1")

res = smf.ols(formula="wage ~ educ", data=wage1)
reg = res.fit()
b = reg.params

# WARNING: Membuktikan property OLS

# NOTE: Pertama
print(
    f"Jumlah dan mean u_hat adalah 0 -> {np.sum(reg.resid)} dan {np.average(reg.resid)}\n"
)

# NOTE: Kedua
print(
    f"Hasil perkalian x dan u_hat adalah 0 maka cov(x, u_hat) = 0 -> {np.cov(wage1['educ'], reg.resid)[1,0]}\n"
)

# NOTE: Ketiga
print(
    f"y_bar {np.average(wage1['wage'])} == {np.average(wage1['educ']) * b.iloc[1] + b.iloc[0]}"
)

print(b)
