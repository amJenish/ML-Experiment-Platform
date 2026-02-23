from pydantic import BaseModel
from typing import Optional, Literal, Dict
from dataclasses import dataclass

NullStrategy = Literal["drop_row", "drop_col", "fill_value", "mean", "median", "mode"]
Transform = Literal["none", "standardize", "minmax", "onehot", "label_encode"]

@dataclass
class ColumnPlan(BaseModel):
    null_strategy: NullStrategy = "drop_row"
    fill_value: Optional[object] = None
    transform: Transform = "none"

@dataclass
class PreprocessPlan(BaseModel):
    dataset_id: str
    target_col: str
    columns: Dict[str, ColumnPlan] 