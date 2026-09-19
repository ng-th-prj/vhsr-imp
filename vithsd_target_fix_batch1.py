from llm_target_fix_model1_prompt1 import TargetCountSchema
import pandas as pd
import json
import os

INPUT_PATH = "datasets/vithsd/train.csv"
OUTPUT_PATH = "datasets/vithsd/train_with_target_count.csv"

df = pd.read_csv(INPUT_PATH)
df.drop(columns=["Unnamed: 0"], inplace=True, errors="ignore")

# Resume point
if os.path.exists(OUTPUT_PATH):
    existing = pd.read_csv(OUTPUT_PATH)
    start_idx = int(existing["source_idx"].max()) + 1
else:
    start_idx = 0

print(f"Starting from row {start_idx}/{len(df)}")

for idx in range(start_idx, len(df)):
    text = df.loc[idx, "content"]

    try:
        target_count_schema = TargetCountSchema(0, 0, [], [])
        target_count_schema.llm_call(text)

        row = {
            "source_idx": idx,
            "content": text,
            "individual": target_count_schema.individual_count,
            "group": target_count_schema.group_count,
            "individual_targets": json.dumps(
                target_count_schema.individual_targets,
                ensure_ascii=False
            ),
            "group_targets": json.dumps(
                target_count_schema.group_targets,
                ensure_ascii=False
            ),
        }

        pd.DataFrame([row]).to_csv(
            OUTPUT_PATH,
            mode="a",
            header=not os.path.exists(OUTPUT_PATH),
            index=False,
        )

        print(
            f"[{idx + 1}/{len(df)}] "
            f"individual={row['individual']} "
            f"group={row['group']}"
        )

    except Exception as e:
        print(f"[ERROR row {idx}] {e}")
        break