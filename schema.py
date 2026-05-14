from pydantic import BaseModel, create_model
from typing import Optional



# User Input to Get Price
class BankruptcySchema(BaseModel):
    company_id: Optional[int] = None


# Use dictionary comprehension to generate features
features = {
    f"feat_{i}": (float, ...) for i in range(1, 65)
    }


# Create final input model dynamically and inherit BankruptcySchema
BankruptcyInput = create_model(
    "BankruptcyInput",
    __base__= BankruptcySchema, # inherits from BankruptcySchema module
    **features
)


# The Response to the User
class PredictionResponse(BaseModel):
    company_id: Optional[int]
    bankrupt: bool
    probability: float
    model_version: str = "v1.0-decision.tree"


