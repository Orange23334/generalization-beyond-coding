"""Print the instance ids of an id file, space-separated, in the order the file gives them.

    read_ids.py <ids.json>

The file is a JSON list of integers, or a JSON object whose "ids" key holds that list (the shape of
the sample files). Ids are indexes of the benchmark's instances (`dataset_adapter.load_instance`).
"""
import json
import sys

data = json.load(open(sys.argv[1], encoding="utf-8"))
ids = data["ids"] if isinstance(data, dict) else data
print(" ".join(str(int(i)) for i in ids))
