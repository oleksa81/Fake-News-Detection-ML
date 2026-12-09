#PREPROCESSING
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_LOC = BASE_DIR / "data" / "raw"

true_data = pd.read_csv(DATA_LOC / "True.csv")
fake_data = pd.read_csv(DATA_LOC / "Fake.csv")

true_data["label"] = 1
fake_data["label"] = 0

# Combine the true and fake data into a single DataFrame
combined_data = pd.concat([true_data, fake_data], ignore_index=True) #avoid index duplication)

print("Combined dataset shape:", combined_data.shape)
print(combined_data.head())

#check for missing values
print("\nMissing values before cleaning:")
print(combined_data.isnull().sum())

combined_data["title"] = combined_data["title"].fillna("") #missing titles are filled with empty strings
combined_data = combined_data.dropna(subset=["text"]) #remove rows with missing text values

combined_data = combined_data[combined_data["text"].str.strip() != ""] #remove rows with empty text values



# separate the content into a new column for easier processing
#content will be passed to BERT
combined_data["content"] = (
    combined_data["title"] + " " + combined_data["text"]
).str.strip()



#check for duplicates
conflicting = combined_data.groupby("content")["label"].transform("nunique") > 1 # remove rows with conflicting labels (same content but different labels)

print("Conflicting rows:", conflicting.sum())

combined_data = combined_data[~conflicting] # remove conflicting rows


print("Duplicates before cleaning:",
      combined_data.duplicated(subset=["content"]).sum()) # check for duplicates based on content

combined_data = combined_data.drop_duplicates(subset=["content"]) # remove duplicates based on content





#SHUFFLE the dataset to ensure randomness
data = combined_data[["content", "label"]]

data = data.sample(
    frac=1, # shuffle the entire dataset
    random_state=42 # set a random seed for reproducibility
).reset_index(drop=True) # resets the index


#SAVE the cleaned dataset to a new CSV file
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

data.to_csv(
    OUTPUT_DIR / "clean_news.csv",
    index=False
)