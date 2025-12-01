from pybaseball import batting_stats

df = batting_stats(2023)
print(df.columns)
print(df.head())