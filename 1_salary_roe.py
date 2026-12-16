import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import wooldridge as woo

data: pd.DataFrame = woo.dataWoo("ceosal1")
x = data["roe"]
y = data["salary"]

# the four statistics
var = np.var(x, ddof=1)
cov = np.cov(x, y)[1, 0]
xbar = np.mean(x)
ybar = np.mean(y)

# manual calculation
b1_hat = cov / var
b0_hat = ybar - xbar * b1_hat

print(f"OLS estimators: b1 ({b1_hat}) dan b0 ({b0_hat})")

# statsmodels regression fitting
reg = smf.ols(formula="salary ~ roe", data=data)
result = reg.fit()
b = result.params

print(f"estimator: {b}")
