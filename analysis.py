#FILE ANALYSIS
import pandas as pd
from pathlib import Path

#location of the files
DATA_LOC = Path(__file__).parent / "data" / "raw" 
#location of the true and fake files
true_data_path = DATA_LOC / "True.csv"
fake_data_path = DATA_LOC / "Fake.csv"

true_data = pd.read_csv(true_data_path)
fake_data = pd.read_csv(fake_data_path)

print("True Data:")
print(true_data.head())
print("\nFake Data:")
print(fake_data.head())    

print("\n Missing and Duplicates:")
print("*True Data Missing Values:\n", true_data.isnull().sum())
print("*Fake Data Missing Values:\n", fake_data.isnull().sum())
print("*True Data Duplicates:\n", true_data.duplicated().sum())
print("*Fake Data Duplicates:\n", fake_data.duplicated().sum())