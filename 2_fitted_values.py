import pandas as pd
import statsmodels.formula.api as smf
import wooldridge as woo
import matplotlib.pyplot as plt

data: pd.DataFrame = woo.dataWoo("ceosal1")

# statsmodels regression fitting
reg = smf.ols(formula="salary ~ roe", data=data)
result = reg.fit()
b = result.params

# diagramming
plt.figure(figsize=(12, 9))
plt.plot("roe", "salary", data=data, marker="o", color="grey", linestyle="")
plt.plot(data["roe"], result.fittedvalues, color="green", linestyle="-")
plt.ylabel("CEO Salary")
plt.xlabel("Return on Equity")
plt.savefig("ols_regression.png")
plt.show()

print(f"estimator: {b}")
