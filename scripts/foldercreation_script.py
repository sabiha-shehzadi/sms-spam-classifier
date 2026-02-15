import os

# Define the project structure
project_name = "day1_spam_classifier"
folders = ["data", "scripts", "notebooks"]

# Create main project folder
if not os.path.exists(project_name):
    os.mkdir(project_name)

# Create subfolders
for folder in folders:
    path = os.path.join(project_name, folder)
    if not os.path.exists(path):
        os.mkdir(path)

print(f"Project folder '{project_name}' with subfolders {folders} created successfully!")
