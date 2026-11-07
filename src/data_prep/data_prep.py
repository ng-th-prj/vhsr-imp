from pathlib import Path

import pandas as pd


# Inputs are CSV exports of the original ViHSD xlsx files.
BASE = Path(__file__).resolve().parents[2]
INPUT_DIR = BASE / "data" / "vithsd_cleaned" / "raw"

# Same five categories, in the same order, as the annotation code uses.
CATEGORIES = [
    "individuals",
    "groups",
    "religion_creed",
    "race_ethnicity",
    "politics",
]

# Source headers use singular/slash forms; normalise them to the category names.
RENAME = {
    "individual": "individuals",
    "groups": "groups",
    "religion/creed": "religion_creed",
    "race/ethnicity": "race_ethnicity",
    "politics": "politics",
}

# Gold CSVs are written to data/vithsd_cleaned/, one per split.
OUTPUTS = {
    "train": BASE / "data" / "vithsd_cleaned" / "vithsd_train_gold.csv",
    "dev": BASE / "data" / "vithsd_cleaned" / "vithsd_dev_gold.csv",
    "test": BASE / "data" / "vithsd_cleaned" / "vithsd_test_gold.csv",
}


def _majority(series):
    # Majority vote collapses duplicate comment annotations; mode ties pick the lowest level.
    modes = series.mode()
    if modes.empty:
        return int(series.iloc[0])
    return int(modes.iloc[0])


def _load_split(split):
    frame = pd.read_csv(INPUT_DIR / f"{split}.xlsx.csv")
    # Drop the exported row index and any genuinely empty/error rows.
    frame = frame.drop(columns=["Unnamed: 0"], errors="ignore")
    frame = frame.rename(columns=RENAME)

    frame = frame.dropna(subset=["content"])
    frame["content"] = frame["content"].astype(str).str.strip()
    frame = frame[frame["content"] != ""]
    frame = frame[frame["content"] != "#ERROR!"]

    # Levels are expected to be numeric already; astype raises otherwise.
    for category in CATEGORIES:
        frame[category] = frame[category].astype(int)

    # Invariant: one row per distinct comment, labels combined by majority vote.
    aggregated = frame.groupby("content", as_index=False).agg(
        {category: _majority for category in CATEGORIES}
    )
    return aggregated


def _report(name, frame, excluded):
    # Print label distribution per category, plus how many rows leakage removal dropped.
    print(f"\n{name}: rows={len(frame)} excluded={excluded}")
    for category in CATEGORIES:
        levels = [
            int((frame[category] == level).sum())
            for level in (0, 1, 2, 3)
        ]
        print(
            f"  {category:16s} "
            f"present={int((frame[category] > 0).sum()):5d} "
            f"levels(0/1/2/3)={levels}"
        )


def main():
    train = _load_split("train")
    dev = _load_split("dev")
    test = _load_split("test")

    dev_contents = set(dev["content"])
    test_contents = set(test["content"])

    # Leakage removal: train drops dev+test contents, dev drops test; test stays intact.
    clean_train = train[
        ~train["content"].isin(dev_contents | test_contents)
    ]
    clean_dev = dev[~dev["content"].isin(test_contents)]
    clean_test = test

    excluded_train = len(train) - len(clean_train)
    excluded_dev = len(dev) - len(clean_dev)

    # Write every split, then report it (test has no exclusions applied).
    for frame, path in [
        (clean_train, OUTPUTS["train"]),
        (clean_dev, OUTPUTS["dev"]),
        (clean_test, OUTPUTS["test"]),
    ]:
        frame.to_csv(path, index=False, encoding="utf-8")
        print(f"wrote {path.name} ({len(frame)} rows)")

    _report("train", clean_train, excluded_train)
    _report("dev", clean_dev, excluded_dev)
    _report("test", clean_test, 0)


if __name__ == "__main__":
    main()
