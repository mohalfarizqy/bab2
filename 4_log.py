import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import numpy as np
import pandas as pd
import wooldridge as woo
import seaborn as sns

data = woo.dataWoo("ceosal1")

loglog = smf.ols(formula="np.log(salary) ~ np.log(sales)", data=data)
res = loglog.fit()

print(f"""
Model dengan log: 
{res.params}\n
Model tanpa log: 
{res.params}\n
      """)
