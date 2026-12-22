def get_travel_policy() -> dict:

    return {
        "monthly_limit": 25000,
        "currency": "INR",
        "source": "Travel_Policy.pdf",
        "page": 3
    }


POLICY_TOOL = {
    "type": "function",

    "name": "get_travel_policy",

    "description": (
        "Retrieve the company's monthly "
        "travel expenditure limit."
    ),

    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False
    },

    "strict": True
}