# keep pytest out of the data and output folders (data/chips may be a link to a large shared tree)
collect_ignore = ["data", "results", "logs", "models", ".venv", "wandb"]
