"""Flags every number in README prose (outside the generated tables) that does not occur in results/tables.md or results/summary.csv."""
import re
import pandas as pd

text = open("README.md").read()
prose = re.sub(r"<!-- tables:begin -->.*<!-- tables:end -->", "", text, flags=re.S)
prose = re.sub(r"<!-- tables_s2:begin -->.*<!-- tables_s2:end -->", "", prose, flags=re.S)
prose = re.sub(r"```.*?```", "", prose, flags=re.S)
known = set(re.findall(r"[+-]?\d+\.\d+|\d+", open("results/tables.md").read() + open("results/tables_s2.md").read()))
known |= {k.lstrip("+-") for k in known}
S = pd.read_csv("results/summary.csv")
for nd in (2, 3, 4):
    known |= {f"{x:.{nd}f}" for x in S.value.dropna()}
allow = {"1", "2", "3", "4", "5", "8", "16", "50", "30", "60", "20", "512", "1000", "1059", "294", "7.5", "1.0", "0.5", "0.0", "10000", "100", "2.10", "10", "15", "1.5", "1.6", "0.90", "5", "50", "16", "12", "15", "24", "25", "11", "13", "40"}
bad = sorted({n for n in re.findall(r"(?<![\w.])\d+\.\d+|(?<![\w.])\d+(?![\w.])", prose)} - known - allow)
print("numbers not found in tables/summary:", bad)
