from pathlib import Path
from baseline import load_data
import pandas as pd
data,_=load_data(Path('FPA_FOD_20221014.sqlite'))
train=data[data.FIRE_YEAR.between(1992,2014)]
natural=train[train.target==0]
human=train[train.target==1].sample(n=len(natural),random_state=42)
Path('outputs').mkdir(exist_ok=True)
pd.concat([natural,human]).sample(frac=1,random_state=42).to_csv('outputs/wildfire_undersampled_train.csv',index=False)
