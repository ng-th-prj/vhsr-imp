import pandas as pd

df = pd.read_csv("data/vithsd_cleaned/legacy_target_count/train_with_target_count_final.csv")

df[df['needs_review']==True].to_csv("data/vithsd_cleaned/legacy_target_count/train_with_target_count_final_needs_review.csv", index=False)