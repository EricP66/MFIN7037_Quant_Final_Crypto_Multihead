
import pandas as pd
import numpy as np

df = pd.read_csv("./merged_data/features_multi.csv", parse_dates=["date"])

target = "fwd_ret_7d"
excl   = ["date", "symbol", "open", "high", "low", "close",
          "volume", "quote_volume"]
tgt_cols  = [c for c in df.columns if c.startswith("fwd_")]
feat_cols = [c for c in df.columns if c not in excl + tgt_cols]

records = []
for col in feat_cols:
    overlap = df[[col, target]].dropna()
    if len(overlap) < 500:
        continue
    ic = overlap[col].corr(overlap[target], method="spearman")
    records.append({"feature": col, "IC": round(ic, 4), "n": len(overlap)})

ic_df = (pd.DataFrame(records)
         .set_index("feature")
         .sort_values("IC", key=abs, ascending=False))

print("Top 20 |IC| 最高的因子:")
print(ic_df.head(20).to_string())
print(f"\n总因子数: {len(ic_df)}")
print(f"IC > 0.02  : {(ic_df['IC'] >  0.02).sum()}")
print(f"IC < -0.02 : {(ic_df['IC'] < -0.02).sum()}")
print(f"IC 接近 0  : {(ic_df['IC'].abs() <= 0.02).sum()}")