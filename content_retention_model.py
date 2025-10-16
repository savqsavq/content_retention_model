import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.DataFrame({
    "duration_sec":[180,420,300,260,600,720,240],
    "intro_speed":[1.2,1.5,0.9,1.0,1.6,1.3,1.1],
    "topic_code":[2,1,3,3,2,1,2],
    "retention":[0.52,0.63,0.47,0.58,0.41,0.55,0.60]
})
X = df[["duration_sec","intro_speed","topic_code"]]
y = df["retention"]
m = LinearRegression().fit(X,y)
print("coef:", m.coef_)
print("pred retention for 5-min mid-paced topic2:",
      round(m.predict([[300,1.2,2]])[0],3))