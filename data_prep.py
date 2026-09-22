from pathlib import Path

import pandas as pd


BASE = Path(__file__).resolve().parent
INPUT_DIR = BASE / "datasets" / "vithsd"

CATEGORIES = [
    "individuals",
    "groups",
    "religion_creed",
    "race_ethnicity",
    "politics",
]

RENAME = {
    "individual": "individuals",
    "groups": "groups",
    "religion/creed": "religion_creed",
    "race/ethnicity": "race_ethnicity",
    "politics": "politics",
}

OUTPUTS = {
    "train": BASE / "vithsd_train_gold.csv",
    "dev": BASE / "vithsd_dev_gold.csv",
    "test": BASE / "vithsd_test_gold.csv",
}


def _majority(series):
    modes = series.mode()
    if modes.empty:
        return int(series.iloc[0])
    return int(modes.iloc[0])


def _load_split(split):
    frame = pd.read_csv(INPUT_DIR / f"{split}.xlsx.csv")
    frame = frame.drop(columns=["Unnamed: 0"], errors="ignore")
    frame = frame.rename(columns=RENAME)

    frame = frame.dropna(subset=["content"])
    frame["content"] = frame["content"].astype(str).str.strip()
    frame = frame[frame["content"] != ""]
    frame = frame[frame["content"] != "#ERROR!"]

    for category in CATEGORIES:
        frame[category] = frame[category].astype(int)

    aggregated = frame.groupby("content", as_index=False).agg(
        {category: _majority for category in CATEGORIES}
    )
    return aggregated


def _report(name, frame, excluded):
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

    clean_train = train[
        ~train["content"].isin(dev_contents | test_contents)
    ]
    clean_dev = dev[~dev["content"].isin(test_contents)]
    clean_test = test

    excluded_train = len(train) - len(clean_train)
    excluded_dev = len(dev) - len(clean_dev)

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
