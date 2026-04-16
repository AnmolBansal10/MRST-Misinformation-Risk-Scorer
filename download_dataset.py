import kagglehub
import json

print("Downloading LIAR Dataset...")
liar_path = kagglehub.dataset_download("doanquanvietnamca/liar-dataset")
print("Path to LIAR dataset files:", liar_path)

print("\nDownloading FAKENEWSNET Dataset...")
fnn_path = kagglehub.dataset_download("mdepak/fakenewsnet")
print("Path to FAKENEWSNET dataset files:", fnn_path)

print("\nDownloading COVID-19 MISINFORMATION TWEETS Dataset...")
covid_path = kagglehub.dataset_download("arashnic/misinfo-graph")
print("Path to COVID dataset files:", covid_path)

# Save the paths to a JSON file so train_pipeline.py can read them
paths = {
    "liar": liar_path,
    "fakenewsnet": fnn_path,
    "covid": covid_path
}
with open("dataset_paths.json", "w") as f:
    json.dump(paths, f)
print("\n✅ All dataset paths saved successfully.")