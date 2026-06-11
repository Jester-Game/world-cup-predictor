"""L0 ingestion: loaders for every raw source in the data room.

Each module owns one source and exposes plain load functions that return
polars frames (lazy for the large Transfermarkt tables). No model logic here.
"""
