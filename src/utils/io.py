import os
import pandas as pd
from typing import Optional

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def read_csv_maybe(path: str) -> Optional[pd.DataFrame]:
    return pd.read_csv(path) if os.path.exists(path) else None
