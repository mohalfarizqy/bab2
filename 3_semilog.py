import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import numpy as np
import pandas as pd
import wooldridge as woo
import seaborn as sns

data = woo.dataWoo("wage1")

logreg = smf.ols(formula="np.log(wage) ~ educ", data=data)
reg = smf.ols(formula="wage ~ educ", data=data)

logres = logreg.fit()
regres = reg.fit()

print(f"""
Model dengan log: 
{logres.params}\n
Model tanpa log: 
{regres.params}\n
      """)

plt.plot(data["educ"], data["wage"], linestyle="", marker="o", color="black")
plt.plot(data["educ"], np.log(data["wage"]), linestyle="", marker="o", color="red")
plt.xlabel("Education (in years)")
plt.ylabel("Wage Increases (in %)")
plt.title("Linear vs Non-linear regression with Matplotlib")
plt.savefig("matplotlib_lin_nonlin.png")

# sns.scatterplot(data=data, x="educ", y="wage", marker="o")
sns.scatterplot(x=data["educ"], y=np.log(data["wage"]), marker="x")
plt.xlabel("Education (in years)")
plt.ylabel("Wage Increases (in %)")
plt.savefig("seaborn_lin_nonlin.png")
