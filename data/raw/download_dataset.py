import kagglehub

# Download latest version
path = kagglehub.dataset_download("fedesoriano/air-quality-data-set")

print("Path to dataset files:", path)