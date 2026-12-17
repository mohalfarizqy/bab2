import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import wooldridge as woo
import matplotlib.pyplot as plt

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
ori = smf.ols("salary ~ 0 + roe", data=data)
const = smf.ols("salary ~ 1", data=data)
result = reg.fit()
orires = ori.fit()
conres = const.fit()
breg = result.params
orig = orires.params
conrig = conres.params
vary = np.var(data["salary"])

# cheating
print(result.summary())
print(orires.summary())
print(conres.summary())

# fitted values
orif = orires.fittedvalues
conf = conres.fittedvalues
bf = result.fittedvalues

# y_hat
yh_ori = orig.iloc[0] * data["roe"]
yh_con = conrig.iloc[0]
yh_n = breg.iloc[0] + breg.iloc[1] * data["roe"]

varconf = np.var(yh_con)
varorif = np.var(yh_ori)
varbf = np.var(yh_n)
print(f"estimator normal: \n{breg}\n dengan R2: {varbf/vary}\n")
print(f"estimator origin: \n{orig}\n dengan R2: {varorif/vary}\n")
print(f"estimator constant: \n{conrig}\n dengan R2: {varconf/vary}\n")

plt.plot("roe", "salary", data=data, linestyle="", marker="o")
plt.plot(data["roe"], bf, linestyle="-", color="black", label="Regular")
plt.plot(data["roe"], orif, linestyle="-", label="Origin")
plt.plot(data["roe"], conf, linestyle="--", label="Constant")
plt.legend()
plt.savefig("special_regression.png")
plt.show()
